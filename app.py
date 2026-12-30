"""HSH HDR Studio - private web app for merging bracketed RAWs into edited photos."""
import hmac
import json
import time
import os
import re
import secrets
import threading
import zipfile

from flask import (Flask, abort, jsonify, redirect, render_template_string, request, Response, send_file,
                   session, url_for)
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename

from dropbox_client import Dropbox, DropboxError
import raw_io
from web_assets import CSS, JS, INDEX_HTML, LOGIN_HTML
import adjust
from jobs import STATUS_LABELS, JobStore, Worker, apply_adjustments, fetch_delivered, write_edit_preview

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
os.makedirs(DATA_DIR, exist_ok=True)
APP_PASSWORD = os.environ.get('APP_PASSWORD', '')


def _secret_key():
    if os.environ.get('SECRET_KEY'):
        return os.environ['SECRET_KEY']
    p = os.path.join(DATA_DIR, 'secret.key')
    if not os.path.exists(p):
        with open(p, 'w') as fh:
            fh.write(secrets.token_hex(32))
    return open(p).read().strip()


app = Flask(__name__, static_folder=None)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.secret_key = _secret_key()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax',
                  PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 30, MAX_CONTENT_LENGTH=None)

store = JobStore(DATA_DIR)
# One Dropbox per company. Both can use the same Dropbox app (key/secret); CR8LA may also have
# its own app via DROPBOX_APP_KEY_CR8LA / DROPBOX_APP_SECRET_CR8LA.
_KEY, _SECRET = os.environ.get('DROPBOX_APP_KEY'), os.environ.get('DROPBOX_APP_SECRET')
ACCOUNTS = {
    'hsh': Dropbox(DATA_DIR, _KEY, _SECRET),
    'cr8la': Dropbox(DATA_DIR, os.environ.get('DROPBOX_APP_KEY_CR8LA') or _KEY,
                     os.environ.get('DROPBOX_APP_SECRET_CR8LA') or _SECRET, account='cr8la'),
}
ACCOUNT_LABELS = {'hsh': 'HSH', 'cr8la': 'CR8LA'}
dbx = ACCOUNTS['hsh']
worker = Worker(store, ACCOUNTS, retention_days=int(os.environ.get('KEEP_DAYS', '14')))


def _account(value):
    return value if value in ACCOUNTS else 'hsh'
worker.start()


def _clickup_watch():
    """Every few minutes: photo tasks that reached "uploads completed" start editing by
    themselves (RAW link from the task description), the task goes to "in-progess", and when
    HIGH + MLS are delivered it goes to "done - ready for review"."""
    import clickup_client as cu
    seen_p = os.path.join(DATA_DIR, 'clickup_started.json')
    every = int(os.environ.get('CLICKUP_POLL_MIN', '5')) * 60
    time.sleep(30)
    while True:
        try:
            if cu.configured() and ACCOUNTS['hsh'].connected:
                try:
                    seen = json.load(open(seen_p))
                except Exception:
                    seen = {}
                for t in cu.ready_photo_tasks():
                    if t['id'] in seen:
                        continue
                    detail = cu.task_detail(t['id'])
                    link = cu.raw_link(detail.get('markdown_description') or detail.get('description') or '')
                    if not link:
                        cu.set_status(t['id'], t['status']['status'],
                                      'HSH Studio: no RAW Dropbox link in the description, so editing did not start.')
                        seen[t['id']] = 'no link'
                        continue
                    street = (detail.get('list') or {}).get('name') or t['name'].split(',')[0]
                    tags = {x.get('name', '').lower() for x in detail.get('tags', [])}
                    look = 'natural' if 'natural' in tags else os.environ.get('CLICKUP_LOOK', 'hsh')
                    job = store.create(street, 'dropbox', link=link, address=_clean_address(street),
                                       account='hsh', look=look)
                    job['clickup_task'] = t['id']
                    store.save(job)
                    seen[t['id']] = job['id']
                    cu.set_status(t['id'], cu.WORKING_STATUS,
                                  f'HSH Studio started editing ({look} look). The photos will go to HIGH RESOLUTION '
                                  f'and MLS RESOLUTION and this task will move to "{cu.DONE_STATUS}".')
                    print(f"[clickup] started {t['name']} -> job {job['id']}")
                    worker.wake.set()
                with open(seen_p, 'w') as fh:
                    json.dump(seen, fh)
        except Exception as e:
            print(f'[clickup] watch: {e}')
        time.sleep(every)


threading.Thread(target=_clickup_watch, daemon=True).start()


# ------------------------------------------------------------------ auth --

@app.before_request
def _require_login():
    if request.endpoint in ('login', 'static_css', 'health'):
        return None
    if not APP_PASSWORD:
        return ('Set the APP_PASSWORD variable in Railway to finish setup.', 503)
    if not session.get('ok'):
        if request.path.startswith('/api/'):
            return jsonify(error='Please sign in again.'), 401
        return redirect(url_for('login', next=request.path))
    return None


@app.route('/static/style.css')
def static_css():
    return Response(CSS, mimetype='text/css')


@app.route('/static/app.js')
def static_js():
    return Response(JS, mimetype='application/javascript')


@app.route('/login', methods=['GET', 'POST'])
def login():
    error = ''
    if request.method == 'POST':
        if APP_PASSWORD and hmac.compare_digest(request.form.get('password', ''), APP_PASSWORD):
            session.permanent = True
            session['ok'] = True
            nxt = request.args.get('next', '/')
            return redirect(nxt if nxt.startswith('/') and not nxt.startswith('//') else '/')
        error = 'That password is not right.'
    return render_template_string(LOGIN_HTML, error=error)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/health')
def health():
    return 'ok'


# ---------------------------------------------------------------- pages --

@app.route('/')
def index():
    return render_template_string(INDEX_HTML)


# -------------------------------------------------------------- dropbox --

def _redirect_uri():
    return url_for('dropbox_callback', _external=True)


@app.route('/dropbox/connect')
def dropbox_connect():
    acct = _account(request.args.get('account'))
    d = ACCOUNTS[acct]
    if not d.configured:
        return ('Add DROPBOX_APP_KEY and DROPBOX_APP_SECRET in Railway first.', 400)
    state = secrets.token_urlsafe(16)
    session['dbx_state'], session['dbx_account'] = state, acct
    # force_reapprove + the account chooser so the second company can sign in with its own login
    return redirect(d.auth_url(_redirect_uri(), state) + '&force_reapprove=true')


@app.route('/dropbox/callback')
def dropbox_callback():
    acct = _account(session.pop('dbx_account', 'hsh'))
    if request.args.get('state') != session.pop('dbx_state', None):
        return ('Dropbox sign-in expired. Go back and click "Connect Dropbox" again.', 400)
    if request.args.get('error'):
        return redirect('/?dropbox=cancelled')
    try:
        ACCOUNTS[acct].finish_auth(request.args.get('code', ''), _redirect_uri())
    except DropboxError as e:
        return (str(e), 400)
    me = ACCOUNTS[acct].account_name
    for other, d in ACCOUNTS.items():
        if other != acct and me and d.connected and d.account_name == me:
            ACCOUNTS[acct].disconnect()
            return (f'That is the same Dropbox account already connected as {ACCOUNT_LABELS[other]} ({me}). '
                    f'Sign out of Dropbox in this browser (or use a private window), then click '
                    f'"Connect {ACCOUNT_LABELS[acct]}" again and sign in with the {ACCOUNT_LABELS[acct]} account.', 400)
    return redirect('/?dropbox=connected')


@app.route('/api/dropbox/disconnect', methods=['POST'])
def dropbox_disconnect():
    data = request.get_json(force=True, silent=True) or {}
    ACCOUNTS[_account(data.get('account') or request.args.get('account'))].disconnect()
    return jsonify(ok=True)


# ------------------------------------------------------------------ api --

def _public(job, full=False):
    j = {k: job[k] for k in ('id', 'name', 'source', 'status', 'message', 'created', 'raw_count',
                             'sets_total', 'sets_done', 'dropbox_dest', 'saved_count', 'error',
                             'save_to_dropbox')}
    j['account'] = job.get('account') or 'hsh'
    j['account_label'] = ACCOUNT_LABELS.get(j['account'], j['account'])
    j['status_label'] = STATUS_LABELS.get(job['status'], job['status'])
    j['photo_count'] = len(job['photos'])
    j['save_error'] = job.get('save_error', '')
    j['local_count'] = sum(1 for p in job['photos'] if not p.get('in_dropbox'))
    j['failed'] = job['failed']
    j['approved_count'] = sum(1 for p in job['photos'] if p.get('approved'))
    j['applying'] = job.get('applying', '')
    if full:
        j['photos'] = job['photos']
    else:
        j['cover'] = job['photos'][0]['name'] if job['photos'] else ''
    return j


@app.route('/api/status')
def api_status():
    accounts = [{'id': k, 'label': ACCOUNT_LABELS[k], 'configured': d.configured, 'connected': d.connected,
                 'account_name': d.account_name} for k, d in ACCOUNTS.items()]
    return jsonify(dropbox_configured=dbx.configured, dropbox_connected=dbx.connected,
                   dropbox_account=dbx.account_name, accounts=accounts,
                   jobs=[_public(j) for j in store.all()[:60]])


_LINK_RE = re.compile(r'^https://(www\.)?dropbox\.com/', re.I)


def _clean_address(text):
    """Property address as typed -> safe for file names (keeps commas, # and the like)."""
    a = re.sub(r'[/\\:]+', '-', (text or '').strip())
    a = re.sub(r"[^A-Za-z0-9 .,#&'()-]+", '', a)
    a = re.sub(r'\s+', ' ', a).strip(' -.')
    return a[:100]


@app.route('/api/jobs', methods=['POST'])
def api_create():
    data = request.get_json(force=True, silent=True) or {}
    source = data.get('source', 'dropbox')
    per_set = int(data.get('per_set') or 0)
    sky_replace = bool(data.get('sky_replace'))
    look = 'natural' if data.get('look') == 'natural' else 'hsh'
    name = (data.get('name') or '').strip()[:120]
    # the address the team types names the photos: "<address>- HsHProd-<n>.jpg" (CR8LA: "- CR8LA-<n>")
    address = _clean_address(name)
    acct = _account(data.get('account'))
    label = ACCOUNT_LABELS[acct]
    if source == 'dropbox':
        link = (data.get('link') or '').strip()
        if not _LINK_RE.match(link):
            return jsonify(error='Paste a Dropbox folder link (it starts with https://www.dropbox.com/).'), 400
        d = ACCOUNTS[acct]
        if not d.connected:
            return jsonify(error=f'Connect the {label} Dropbox first (button at the top).'), 400
        try:
            meta = d.link_metadata(link)
        except DropboxError as e:
            return jsonify(error=f'The {label} Dropbox could not open that link. Check the link, or whether it '
                                 f'belongs to the other company. ({e})'), 400
        name = name or meta.get('name', '')
        job = store.create(name or 'Dropbox folder', 'dropbox', link=link, per_set=per_set,
                           save_to_dropbox=data.get('save_to_dropbox', True), address=address, account=acct,
                           sky_replace=sky_replace, look=look)
        worker.wake.set()
    else:
        job = store.create(name or 'Uploaded RAWs', 'upload', per_set=per_set, save_to_dropbox=False,
                           address=address, account=acct, sky_replace=sky_replace, look=look)
    return jsonify(_public(job))


@app.route('/api/jobs/<jid>/upload', methods=['POST'])
def api_upload(jid):
    job = store.get(jid)
    if not job or job['status'] != 'receiving':
        abort(404)
    saved = 0
    for f in request.files.getlist('files'):
        fname = secure_filename(f.filename or '')
        if not fname or not raw_io.is_raw(fname):
            continue
        f.save(os.path.join(store.dir(jid), 'raw', fname))
        saved += 1
    return jsonify(saved=saved)


@app.route('/api/jobs/<jid>/start', methods=['POST'])
def api_start(jid):
    job = store.get(jid)
    if not job or job['status'] != 'receiving':
        abort(404)
    job['status'] = 'queued'
    store.save(job)
    worker.wake.set()
    return jsonify(_public(job))


@app.route('/api/jobs/<jid>')
def api_job(jid):
    job = store.get(jid)
    if not job:
        abort(404)
    return jsonify(_public(job, full=True))


@app.route('/api/jobs/<jid>/retry', methods=['POST'])
def api_retry(jid):
    job = store.get(jid)
    if not job or not (job['status'] == 'error' or (job['status'] == 'done' and job.get('save_error'))):
        abort(404)
    job['status'], job['error'], job['message'] = 'queued', '', 'Retrying'
    job['save_error'] = ''  # try saving to Dropbox again too (e.g. after fixing permissions)
    store.save(job)
    worker.wake.set()
    return jsonify(_public(job))


@app.route('/api/jobs/<jid>/retry_failed', methods=['POST'])
def api_retry_failed(jid):
    """Edit again only the photos that failed (finished photos and QC work are kept)."""
    job = store.get(jid)
    if not job or job['source'] != 'dropbox' or job['status'] not in ('review', 'done') or not job['failed']:
        abort(404)
    # damaged RAW files stay listed; everything else is tried again
    job['failed'] = [f for f in job['failed'] if 'could not be read' in f.get('error', '')]
    job['status'], job['message'] = 'queued', 'Editing the photos that failed'
    store.save(job)
    worker.wake.set()
    return jsonify(_public(job))


@app.route('/api/jobs/<jid>', methods=['DELETE'])
def api_delete(jid):
    job = store.get(jid)
    if not job:
        abort(404)
    if worker.current == jid:
        return jsonify(error='This job is running; wait for it to finish.'), 409
    store.delete(jid)
    return jsonify(ok=True)


_NAME_RE = re.compile(r"^[A-Za-z0-9._ ,#&'()-]+$")

# ------------------------------------------------------------- QC review --
# One adjustment at a time (each full-size photo needs a few hundred MB while it is redone),
# and every change to a job's photo list re-reads the job first so nothing is overwritten.
_adjust_lock = threading.Lock()
_job_lock = threading.Lock()


def _review_job(jid):
    job = store.get(jid)
    if not job:
        abort(404)
    if job['status'] != 'review':
        return job, (jsonify(error='Photos can be adjusted once editing has finished '
                                   '(and not while they are being sent to Dropbox).'), 409)
    if job.get('applying'):
        return job, (jsonify(error='Settings are being applied to all photos; wait a moment.'), 409)
    return job, None


def _photo(job, name):
    for p in job['photos']:
        if p['name'] == name:
            return p
    abort(404)


def _update_photo(jid, name, **fields):
    with _job_lock:
        job = store.get(jid)
        p = _photo(job, name)
        p.update(fields)
        store.save(job)
        return job, p


@app.route('/api/jobs/<jid>/photos/<name>/adjust', methods=['POST'])
def api_adjust(jid, name):
    job, err = _review_job(jid)
    if err:
        return err
    p = _photo(job, name)
    if p.get('in_dropbox') and not job.get('auto_deliver'):
        return jsonify(error='This photo is already in Dropbox.'), 409
    data = request.get_json(force=True, silent=True) or {}
    with _adjust_lock:
        try:
            if job.get('auto_deliver') and p.get('delivered'):
                fetch_delivered(store, job, name, ACCOUNTS[_account(job.get('account'))])
            s = apply_adjustments(store, job, name, data.get('settings') or {})
        except Exception as e:
            return jsonify(error=f'Could not apply the changes: {e}'), 500
    fields = {'adjust': s}
    if 'approved' in data:
        fields['approved'] = bool(data['approved'])
    if job.get('auto_deliver') and p.get('delivered'):
        fields['delivered'] = False          # revision: send this photo again (replaces HIGH + MLS)
    job, p = _update_photo(jid, name, **fields)
    if job.get('auto_deliver') and not p.get('delivered'):
        with _job_lock:
            job = store.get(jid)
            job['status'], job['save_error'] = 'send_queued', ''
            store.save(job)
        worker.wake.set()
    return jsonify(photo=p, job=_public(job))


@app.route('/api/jobs/<jid>/photos/<name>/approve', methods=['POST'])
def api_approve(jid, name):
    job, err = _review_job(jid)
    if err:
        return err
    if _photo(job, name).get('in_dropbox'):
        return jsonify(error='This photo is already in Dropbox.'), 409
    data = request.get_json(force=True, silent=True) or {}
    job, p = _update_photo(jid, name, approved=bool(data.get('approved', True)))
    return jsonify(photo=p, job=_public(job))


@app.route('/api/jobs/<jid>/approve_all', methods=['POST'])
def api_approve_all(jid):
    job, err = _review_job(jid)
    if err:
        return err
    with _job_lock:
        job = store.get(jid)
        for p in job['photos']:
            if not p.get('in_dropbox'):
                p['approved'] = True
        store.save(job)
    return jsonify(_public(job, full=True))


def _apply_all_worker(jid, settings):
    try:
        names = [p['name'] for p in store.get(jid)['photos'] if not p.get('in_dropbox')]
        for k, name in enumerate(names, 1):
            with _job_lock:
                job = store.get(jid)
                job['applying'] = f'Applying to photo {k} of {len(names)}'
                store.save(job)
            with _adjust_lock:
                try:
                    ph = _photo(job, name)
                    if job.get('auto_deliver') and ph.get('delivered'):
                        fetch_delivered(store, job, name, ACCOUNTS[_account(job.get('account'))])
                    s = apply_adjustments(store, job, name, settings)
                except Exception as e:
                    print(f'[apply-all] {name}: {e}')
                    continue
            if job.get('auto_deliver'):
                _update_photo(jid, name, adjust=s, delivered=False)
            else:
                _update_photo(jid, name, adjust=s)
    finally:
        with _job_lock:
            job = store.get(jid)
            if job:
                job['applying'] = ''
                if job.get('auto_deliver') and any(not p.get('delivered') for p in job['photos']):
                    job['status'], job['save_error'] = 'send_queued', ''   # send the revisions
                store.save(job)
        worker.wake.set()


@app.route('/api/jobs/<jid>/apply_all', methods=['POST'])
def api_apply_all(jid):
    job, err = _review_job(jid)
    if err:
        return err
    data = request.get_json(force=True, silent=True) or {}
    settings = adjust.clean(data.get('settings') or {})
    with _job_lock:
        job = store.get(jid)
        job['applying'] = 'Starting'
        store.save(job)
    threading.Thread(target=_apply_all_worker, args=(jid, settings), daemon=True).start()
    return jsonify(_public(job))


@app.route('/api/jobs/<jid>/send', methods=['POST'])
def api_send(jid):
    job, err = _review_job(jid)
    if err:
        return err
    if not (job.get('save_to_dropbox') and job.get('dropbox_dest')):
        return jsonify(error='This edit has no Dropbox folder to save to; use Download all.'), 400
    if not any(p.get('approved') and not p.get('in_dropbox') for p in job['photos']):
        return jsonify(error='Approve at least one photo first.'), 400
    acct = _account(job.get('account'))
    if not ACCOUNTS[acct].connected:
        return jsonify(error=f'Connect the {ACCOUNT_LABELS[acct]} Dropbox first (button at the top).'), 400
    with _job_lock:
        job = store.get(jid)
        job['status'], job['save_error'] = 'send_queued', ''
        store.save(job)
    worker.wake.set()
    return jsonify(_public(job))


@app.route('/jobs/<jid>/edit/<name>.jpg')
def job_edit_image(jid, name):
    """The untouched edit, at editor size: the browser applies the sliders to it live."""
    job = store.get(jid)
    if not job or not _NAME_RE.match(name):
        abort(404)
    d = store.dir(jid)
    p = os.path.join(d, 'preview', f'{name}_edit.jpg')
    if not os.path.exists(p):  # photos edited before the review step existed
        src = next((x for x in (os.path.join(d, 'orig', name + '.jpg'), os.path.join(d, 'out', name + '.jpg'))
                    if os.path.exists(x)), None)
        if not src:
            abort(404)
        import cv2
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        write_edit_preview(d, name, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        del img
    return send_file(p, mimetype='image/jpeg', max_age=0)


@app.route('/jobs/<jid>/<kind>/<name>.jpg')
def job_image(jid, kind, name):
    job = store.get(jid)
    if not job or not _NAME_RE.match(name) or kind not in ('before', 'after', 'full'):
        abort(404)
    d = store.dir(jid)
    p = os.path.join(d, 'out', name + '.jpg') if kind == 'full' else os.path.join(d, 'preview', f'{name}_{kind}.jpg')
    if not os.path.exists(p):
        abort(404)
    return send_file(p, mimetype='image/jpeg', as_attachment=kind == 'full', download_name=name + '.jpg',
                     max_age=0)


@app.route('/jobs/<jid>/download.zip')
def job_zip(jid):
    job = store.get(jid)
    if not job:
        abort(404)
    d = store.dir(jid)
    zp = os.path.join(d, 'photos.zip')
    names = [p['name'] for p in job['photos'] if os.path.exists(os.path.join(d, 'out', p['name'] + '.jpg'))]
    if not names:
        abort(404)
    if not os.path.exists(zp) or os.path.getmtime(zp) < job['updated']:
        with zipfile.ZipFile(zp + '.tmp', 'w', zipfile.ZIP_STORED) as z:
            for n in names:
                z.write(os.path.join(d, 'out', n + '.jpg'), n + '.jpg')
        os.replace(zp + '.tmp', zp)
    safe = re.sub(r'[^A-Za-z0-9 ._-]+', '', job['name'])[:80] or 'photos'
    return send_file(zp, mimetype='application/zip', as_attachment=True, download_name=f'{safe} - edited.zip')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', '8080')), threaded=True)
