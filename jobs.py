"""Job storage and the background worker that runs the HDR engine."""
import datetime
import gc
import json
import os
import shutil
import threading
import time
import traceback
import uuid

import cv2

import adjust
import pipeline
import raw_io

STATUS_LABELS = {
    'receiving': 'Receiving files',
    'queued': 'Waiting in line',
    'downloading': 'Downloading RAWs from Dropbox',
    'grouping': 'Sorting brackets',
    'processing': 'Editing photos',
    'saving': 'Saving to Dropbox',
    'review': 'Ready for review',
    'send_queued': 'Waiting to send to Dropbox',
    'sending': 'Sending approved photos to Dropbox',
    'done': 'Done',
    'error': 'Stopped with an error',
}


class JobStore:
    def __init__(self, data_dir):
        self.root = os.path.join(data_dir, 'jobs')
        os.makedirs(self.root, exist_ok=True)
        self.lock = threading.RLock()

    def dir(self, jid):
        return os.path.join(self.root, jid)

    def create(self, name, source, link='', per_set=0, save_to_dropbox=True, address='', account='hsh', sky_replace=False, look='hsh'):
        jid = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
        d = self.dir(jid)
        for sub in ('raw', 'out', 'preview'):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        job = {'id': jid, 'name': name, 'source': source, 'link': link, 'per_set': per_set,
               'save_to_dropbox': bool(save_to_dropbox and source == 'dropbox'),
               'status': 'receiving' if source == 'upload' else 'queued', 'message': '',
               'created': time.time(), 'updated': time.time(), 'raw_count': 0,
               'sets_total': 0, 'sets_done': 0, 'photos': [], 'failed': [], 'dropbox_dest': '',
               'saved_count': 0, 'error': '', 'address': address or '', 'account': account or 'hsh',
               'sky_replace': bool(sky_replace), 'look': look or 'hsh',
               # straight to the property's HIGH RESOLUTION + MLS RESOLUTION folders, no approval step
               'auto_deliver': bool(save_to_dropbox and source == 'dropbox' and AUTO_DELIVER)}
        self.save(job)
        return job

    def save(self, job):
        with self.lock:
            job['updated'] = time.time()
            p = os.path.join(self.dir(job['id']), 'job.json')
            tmp = p + '.tmp'
            with open(tmp, 'w') as fh:
                json.dump(job, fh)
            os.replace(tmp, p)

    def get(self, jid):
        if not jid or '/' in jid or '..' in jid:
            return None
        try:
            with open(os.path.join(self.dir(jid), 'job.json')) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def all(self):
        jobs = []
        for jid in sorted(os.listdir(self.root), reverse=True):
            j = self.get(jid)
            if j:
                jobs.append(j)
        return jobs

    def delete(self, jid):
        if self.get(jid):
            shutil.rmtree(self.dir(jid), ignore_errors=True)


class Worker(threading.Thread):
    """Processes one job at a time (the engine needs ~3-4 GB of memory per photo)."""

    def __init__(self, store, dropbox, retention_days=14):
        super().__init__(daemon=True)
        self.store = store
        # one Dropbox per company: {'hsh': Dropbox, 'cr8la': Dropbox}; a single client also works
        self.accounts = dropbox if isinstance(dropbox, dict) else {'hsh': dropbox}
        self.retention_days = retention_days
        self.wake = threading.Event()
        self.current = None

    def run(self):
        # jobs interrupted by a restart go back in line
        for j in self.store.all():
            if j['status'] in ('downloading', 'grouping', 'processing', 'saving'):
                j['status'] = 'queued'
                j['message'] = 'Resumed after a restart'
                self.store.save(j)
            elif j['status'] == 'sending':
                j['status'] = 'send_queued'
                self.store.save(j)
        last_cleanup = 0
        while True:
            if time.time() - last_cleanup > 3600:
                self.cleanup()
                last_cleanup = time.time()
            queued = [j for j in self.store.all() if j['status'] in ('queued', 'send_queued')]
            if not queued:
                self.wake.wait(5)
                self.wake.clear()
                continue
            job = sorted(queued, key=lambda j: j['created'])[0]
            self.current = job['id']
            try:
                if job['status'] == 'send_queued':
                    self.send(job)
                else:
                    self.process(job)
            except Exception as e:  # keep the worker alive whatever happens
                traceback.print_exc()
                job = self.store.get(job['id']) or job
                if job.get('status') in ('sending', 'send_queued'):
                    job['status'], job['save_error'] = 'review', str(e)[:300]
                    self.store.save(job)
                    continue
                if job.get('source') == 'dropbox':  # RAWs can be fetched again on retry
                    shutil.rmtree(os.path.join(self.store.dir(job['id']), 'raw'), ignore_errors=True)
                    os.makedirs(os.path.join(self.store.dir(job['id']), 'raw'), exist_ok=True)
                job['status'] = 'error'
                job['error'] = (f"{e} (while: {job.get('message') or job.get('status')})" if str(e) and not
                                isinstance(e, KeyError) else
                                f"{type(e).__name__} {e} (while: {job.get('message') or job.get('status')})")[:500]
                if isinstance(e, OSError) and e.errno == 28:
                    job['error'] = self._space_report(job)
                self.store.save(job)
            finally:
                self.current = None
                gc.collect()

    def _space_report(self, job):
        """Plain-language 'storage full' message saying what was happening and what uses the space."""
        def size(p):
            tot = 0
            for dp, _, fs in os.walk(p):
                for f in fs:
                    try:
                        tot += os.path.getsize(os.path.join(dp, f))
                    except OSError:
                        pass
            return tot
        try:
            u = shutil.disk_usage(self.store.root)
            jobs_mb = size(self.store.root) // 2**20
            report = (f"Server storage full while: {job.get('message') or job.get('status')}. "
                      f"Storage {u.used // 2**20} of {u.total // 2**20} MB used; HSH Studio jobs use {jobs_mb} MB. "
                      f"Delete old jobs, or make the Railway volume bigger.")
        except Exception:
            report = 'Server storage full. Delete old jobs, or make the Railway volume bigger.'
        print('[space] ' + report)
        return report[:500]

    def free_space(self, want, keep=None):
        """The server disk is small: when a photo needs room, delete old edits automatically,
        oldest first: edits already sent to Dropbox, then failed ones, then edits waiting for
        review for more than 3 days. The edit running now is never touched."""
        root = self.store.root
        if shutil.disk_usage(root).free >= want:
            return
        jobs = [j for j in self.store.all() if j['id'] != keep]
        def in_dbx(j):
            return bool(j['photos']) and all(p.get('delivered') or p.get('in_dropbox') for p in j['photos'])
        busy = ('queued', 'send_queued', 'downloading', 'grouping', 'processing', 'saving', 'sending', 'receiving')
        # oldest first: sent edits, failed ones, edits already in Dropbox, then any other finished edit
        groups = [[j for j in jobs if j['status'] == 'done'],
                  [j for j in jobs if j['status'] == 'error'],
                  [j for j in jobs if j['status'] == 'review' and in_dbx(j)],
                  [j for j in jobs if j['status'] == 'review' and not in_dbx(j)]]
        order = [j for g in groups for j in sorted(g, key=lambda j: j['created']) if j['status'] not in busy]
        for j in order:
            if shutil.disk_usage(root).free >= want:
                break
            print(f"[disk] deleting old edit {j['id']} ({j['name']}, {j['status']}) to make room")
            self.store.delete(j['id'])

    def cleanup(self):
        cutoff = time.time() - self.retention_days * 86400
        for j in self.store.all():
            if j['created'] < cutoff and j['status'] in ('done', 'error', 'review'):
                self.store.delete(j['id'])

    # ------------------------------------------------------------------------
    def _dbx(self, job):
        """The Dropbox of the company this edit belongs to."""
        return self.accounts.get(job.get('account') or 'hsh') or self.accounts['hsh']

    def _set(self, job, status, message=''):
        job['status'] = status
        job['message'] = message
        self.store.save(job)

    def _save_photo(self, job, photo, d):
        """Upload one finished photo to Dropbox, then free the disk: the site keeps only its
        small previews. If Dropbox refuses (e.g. no write permission), stop trying for this
        job and keep the photos on the site instead, so nothing is lost."""
        if not (job['save_to_dropbox'] and job['dropbox_dest']) or job.get('save_error') or photo.get('in_dropbox'):
            return
        if not photo.get('approved'):  # QC approves each photo before it goes to the client folder
            return
        local = os.path.join(d, 'out', photo['name'] + '.jpg')
        if not os.path.exists(local):
            return
        try:
            self._dbx(job).upload(local, f"{job['dropbox_dest']}/{photo['name']}.jpg")
        except Exception as e:
            traceback.print_exc()
            job['save_error'] = str(e)[:300]
            self.store.save(job)
            return
        photo['in_dropbox'] = True
        job['saved_count'] = sum(1 for p in job['photos'] if p.get('in_dropbox'))
        for f in (local, os.path.join(d, 'orig', photo['name'] + '.jpg')):
            try:
                os.remove(f)
            except OSError:
                pass
        zp = os.path.join(d, 'photos.zip')
        if os.path.exists(zp):
            os.remove(zp)
        self.store.save(job)

    def process(self, job):
        d = self.store.dir(job['id'])
        raw_dir = os.path.join(d, 'raw')

        # 1. find the RAWs and read their EXIF (only the first few KB of each file)
        remote = {}  # local path -> Dropbox path (files are fetched per photo, then deleted)
        infos = {}
        if job['source'] == 'dropbox':
            self._set(job, 'downloading', 'Listing files')
            files = [f for f in self._dbx(job).list_link(job['link']) if raw_io.is_raw(f['name'])]
            # the same frame copied into a sub-folder (e.g. PHOTOS/test) counts once: keep the
            # copy closest to the top of the folder
            uniq = {}
            for f in sorted(files, key=lambda f: f['path'].count('/')):
                uniq.setdefault(f['name'].lower(), f)
            files = list(uniq.values())
            if not files:
                raise RuntimeError('No RAW files found in that Dropbox folder.')
            job['raw_count'] = len(files)
            head = os.path.join(d, 'head.tmp')
            for i, f in enumerate(files, 1):
                local = os.path.join(raw_dir, f['path'].strip('/').replace('/', '__'))
                remote[local] = (f['path'], f['size'])
                self._dbx(job).download_link_head(job['link'], f['path'], head)
                infos[local] = raw_io.read_info(head)
                if i % 10 == 0 or i == len(files):
                    self._set(job, 'downloading', f'Reading RAW info {i} of {len(files)}')
            if os.path.exists(head):
                os.remove(head)
            missing = [loc for loc, v in infos.items() if v['exposure'] is None]
            for k, local in enumerate(missing, 1):
                # camera info not in the first few MB (some cameras store it further in):
                # read the whole file, take the info, and delete it again so the disk stays free
                rp, size = remote[local]
                self._set(job, 'downloading', f'Reading RAW info (full file) {k} of {len(missing)}')
                self._dbx(job).download_link_file(job['link'], rp, local)
                infos[local] = raw_io.read_info(local)
                if infos[local]['exposure'] is None:  # no exposure tag at all: use the RAW's brightness
                    infos[local]['exposure'] = raw_io.quick_brightness(local) or None
                if infos[local]['exposure'] is None:
                    # damaged or not a real RAW: skip it and keep going with the rest of the shoot
                    with open(local, 'rb') as fh:
                        print(f'[unreadable] {rp} size={os.path.getsize(local)} start={fh.read(16)!r}')
                    job['failed'].append({'name': os.path.basename(rp), 'error': 'This RAW file could not be read (damaged or incomplete)'})
                    del infos[local], remote[local]
                os.remove(local)
            raws = sorted(set(infos) | set(remote) | {os.path.join(raw_dir, x) for x in os.listdir(raw_dir)
                                                      if raw_io.is_raw(x)})
            if job['save_to_dropbox'] and not job['dropbox_dest']:
                try:
                    meta = self._dbx(job).link_metadata(job['link'])
                    if meta.get('path_lower') and job.get('auto_deliver'):
                        job['dropbox_dest'], job['street'] = self._property_folder(job, meta['path_lower'])
                    elif meta.get('path_lower'):
                        job['dropbox_dest'] = meta['path_lower'].rstrip('/') + '/edited'
                    else:
                        job['dropbox_dest'] = '/HSH Edited/' + meta.get('name', job['name'])
                except Exception:
                    job['dropbox_dest'] = '/HSH Edited/' + job['name']
                self.store.save(job)
        else:
            raws = sorted(os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if raw_io.is_raw(f))
        job['raw_count'] = len(raws)
        if not raws:
            raise RuntimeError('No RAW files to edit.')

        # 2. group brackets
        self._set(job, 'grouping', 'Sorting brackets into photos')
        sets = pipeline.group_brackets(raws, per_set=int(job.get('per_set') or 0), infos=infos or None)
        # safety: a "photo" with more than 7 frames means the bracket sorting went wrong;
        # split it into the shoot's usual bracket count instead of pulling in dozens of RAWs
        normal = [len(x) for x in sets if 2 <= len(x) <= 7]
        common = max(set(normal), key=normal.count) if normal else 3
        if any(len(x) > 7 for x in sets):
            print(f'[job {job["id"]}] oversized bracket set(s) {[len(x) for x in sets if len(x) > 7]}; splitting by {common}')
        sets = [y for x in sets for y in ([x[k:k + common] for k in range(0, len(x), common)] if len(x) > 7 else [x])]
        job['sets_total'] = len(sets)
        done_names = {p['name'] for p in job['photos']}
        done_frames = {f for p in job['photos'] for f in p.get('frames', [])}
        self.store.save(job)

        # 3. edit each photo
        for i, s in enumerate(sets, 1):
            first = os.path.splitext(os.path.basename(s[0]['path']))[0].split('__')[-1]
            # HSH delivery name when an address was given ("5310 Zelzah Ave- HsHProd-7"),
            # numbered in shooting order; otherwise the camera file name
            name = f"{job['address']}- {name_tag(job.get('account'))}-{i}" if job.get('address') else first + '_HDR'
            frames = [os.path.basename(x['path']).split('__')[-1] for x in s]
            if name in done_names or any(f in done_frames for f in frames):
                continue  # already edited (e.g. when only the failed photos are edited again)
            self._set(job, 'processing', f'Editing photo {i} of {len(sets)}')
            t0 = time.time()
            try:
                need = sum(remote[it['path']][1] for it in s if it['path'] in remote and not os.path.exists(it['path']))
                free = shutil.disk_usage(d).free
                if need and free < need + 60 * 1024 * 1024:
                    self.free_space(need + 120 * 1024 * 1024, keep=job['id'])
                    free = shutil.disk_usage(d).free
                if need and free < need + 60 * 1024 * 1024:
                    raise RuntimeError(f'Not enough free space on the server for this photo '
                                       f'({need // 2**20} MB needed, {free // 2**20} MB free). Delete old jobs and try again.')
                for it in s:  # fetch this photo's brackets from Dropbox
                    if it['path'] in remote and not os.path.exists(it['path']):
                        self._dbx(job).download_link_file(job['link'], remote[it['path']][0], it['path'])
                pipeline.OPTIONS['sky_replace'] = bool(job.get('sky_replace'))
                pipeline.OPTIONS['look'] = job.get('look') or 'hsh'
                out, before, after = pipeline.process_set(s)
                cv2.imwrite(os.path.join(d, 'out', name + '.jpg'), cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(os.path.join(d, 'preview', name + '_before.jpg'),
                            cv2.cvtColor(before, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                cv2.imwrite(os.path.join(d, 'preview', name + '_after.jpg'),
                            cv2.cvtColor(after, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                write_edit_preview(d, name, out)
                del out, before, after
                photo = {'name': name, 'frames': [os.path.basename(x['path']).split('__')[-1] for x in s],
                         'seconds': round(time.time() - t0)}
                job['photos'].append(photo)
            except Exception as e:
                traceback.print_exc()
                job['failed'].append({'name': name, 'error': str(e)[:300]})
            finally:
                if job['source'] == 'dropbox' and remote:
                    for it in s:  # free the disk right away
                        if it['path'] in remote and os.path.exists(it['path']):
                            os.remove(it['path'])
            job['sets_done'] = i
            self.store.save(job)
            gc.collect()

        # 5. tidy up: RAWs are no longer needed
        shutil.rmtree(raw_dir, ignore_errors=True)
        os.makedirs(raw_dir, exist_ok=True)
        # 4. QC reviews, adjusts and approves each photo; only approved ones go to Dropbox
        msg = f"{len(job['photos'])} photos ready for review"
        if job['failed']:
            msg += f", {len(job['failed'])} could not be edited"
        if job.get('auto_deliver') and job['photos'] and job.get('dropbox_dest'):
            for p in job['photos']:
                p['approved'] = True
            self._set(job, 'send_queued', msg + ' - sending to HIGH & MLS RESOLUTION')
            return
        self._set(job, 'review' if job['photos'] else 'done', msg)

    def _property_folder(self, job, link_path):
        """The property folder is the one that holds RAW (the link usually points to RAW or
        RAW/PHOTOS). Returns (path, street name as shown in Dropbox)."""
        parts = link_path.strip('/').split('/')
        idx = next((i for i, x in enumerate(parts) if x == 'raw' or x.startswith('raw ')), None)
        prop = '/' + '/'.join(parts[:idx] if idx else parts[:-1] if len(parts) > 1 else parts)
        street = prop.rsplit('/', 1)[-1]
        try:
            md = self._dbx(job).rpc('files/get_metadata', {'path': prop}, root=True)
            prop = md.get('path_display') or prop
            street = md.get('name') or street
        except Exception:
            pass
        return (prop + '/' + DELIVER_SUB if DELIVER_SUB else prop), street

    def _deliver_photo(self, job, photo, d):
        """HIGH RESOLUTION = the full photo; MLS RESOLUTION = 2048 px wide, about 1 MB. The
        files stay on the site so a revision (Adjust) can be sent again; Dropbox copies are
        replaced."""
        local = os.path.join(d, 'out', photo['name'] + '.jpg')
        if not os.path.exists(local):
            return
        dbx = self._dbx(job)
        try:
            dbx.upload(local, f"{job['dropbox_dest']}/HIGH RESOLUTION/{photo['name']}.jpg")
            mls = os.path.join(d, 'mls.tmp.jpg')
            make_mls(local, mls)
            dbx.upload(mls, f"{job['dropbox_dest']}/MLS RESOLUTION/{photo['name']}.jpg")
            os.remove(mls)
        except Exception as e:
            traceback.print_exc()
            job['save_error'] = str(e)[:300]
            self.store.save(job)
            return
        photo['delivered'] = True
        photo['adjust'] = {}   # the delivered photo is the new starting point for any revision
        job['saved_count'] = sum(1 for p in job['photos'] if p.get('delivered'))
        # the server disk is small: the full-size files live in Dropbox now; a revision
        # brings the delivered photo back (fetch_delivered)
        for f in (local, os.path.join(d, 'orig', photo['name'] + '.jpg')):
            try:
                os.remove(f)
            except OSError:
                pass
        zp = os.path.join(d, 'photos.zip')
        if os.path.exists(zp):
            os.remove(zp)
        self.store.save(job)

    def _send_auto(self, job):
        jid = job['id']
        d = self.store.dir(jid)
        job['save_error'] = ''
        self.store.save(job)
        names = [p['name'] for p in job['photos'] if not p.get('delivered')]
        revision = any(p.get('delivered') for p in job['photos'])
        for k, name in enumerate(names, 1):
            job = self.store.get(jid)
            self._set(job, 'sending', f'Sending {k} of {len(names)} to HIGH & MLS RESOLUTION')
            photo = next((p for p in job['photos'] if p['name'] == name), None)
            if photo:
                self._deliver_photo(job, photo, d)
            if job.get('save_error'):
                break
        job = self.store.get(jid)
        if job.get('save_error'):
            self._set(job, 'review', 'Could not send to Dropbox')
            return
        n = len(job['photos'])
        note = ''
        links_note = ''
        try:
            import clickup_client
            word = 'Revision delivered' if revision else 'Photos edited'
            text = f"{word} by HSH Studio: {n} photos in HIGH RESOLUTION and MLS RESOLUTION."
            links_note = ''
            if clickup_client.configured() and not revision:
                try:
                    dbx = self._dbx(job)
                    high = dbx.folder_link(job['dropbox_dest'] + '/HIGH RESOLUTION')
                    mls = dbx.folder_link(job['dropbox_dest'] + '/MLS RESOLUTION')
                    task_id = job.get('clickup_task')
                    if not task_id:
                        t, _ = clickup_client.find_photo_task(job.get('street') or '')
                        task_id = t and t['id']
                        job['clickup_task'] = task_id or ''
                    if task_id and high and mls:
                        links_note = ' · links added' if clickup_client.put_links(task_id, high, mls) else ' · links NOT added'
                except Exception as e:
                    traceback.print_exc()
                    links_note = f' · links failed ({str(e)[:80]})'
            if job.get('clickup_task') and clickup_client.configured():
                note = clickup_client.mark_task_ready(job['clickup_task'], text)
            else:
                note = clickup_client.mark_ready(job.get('street') or '', text)
        except Exception as e:
            traceback.print_exc()
            note = f'ClickUp: {str(e)[:120]}'
        note += links_note
        job['clickup'] = note
        # stays open for revisions: Adjust a photo and it is sent again
        self._set(job, 'review', f"{n} photos delivered to HIGH & MLS RESOLUTION · {note} · Adjust any photo to send a revision")

    def send(self, job):
        if job.get('auto_deliver'):
            return self._send_auto(job)
        """Upload the approved photos to the client's edited folder. The job is re-read before
        each photo so approvals made on the site meanwhile are not overwritten."""
        jid = job['id']
        d = self.store.dir(jid)
        job['save_error'] = ''
        self.store.save(job)
        names = [p['name'] for p in job['photos'] if p.get('approved') and not p.get('in_dropbox')]
        for k, name in enumerate(names, 1):
            job = self.store.get(jid)
            self._set(job, 'sending', f'Sending {k} of {len(names)} to Dropbox')
            photo = next((p for p in job['photos'] if p['name'] == name), None)
            if photo:
                self._save_photo(job, photo, d)
            if job.get('save_error'):
                break
        job = self.store.get(jid)
        left = sum(1 for p in job['photos'] if not p.get('in_dropbox'))
        if job.get('save_error'):
            self._set(job, 'review', 'Could not send to Dropbox')
        elif left:
            self._set(job, 'review', f"{job['saved_count']} sent to Dropbox · {left} still to review")
        else:
            self._set(job, 'done', f"{job['saved_count']} photos saved to Dropbox")


AUTO_DELIVER = os.environ.get('HSH_AUTO_DELIVER', '1') == '1'
# while testing, deliveries go to <property>/APP TEST/HIGH RESOLUTION etc. so the client's real
# folders are untouched; set HSH_DELIVER_SUB=none in Railway to deliver to the real folders
DELIVER_SUB = os.environ.get('HSH_DELIVER_SUB', 'APP TEST').strip()
if DELIVER_SUB.lower() in ('', 'none', 'off', '0'):
    DELIVER_SUB = ''
MLS_WIDTH = int(os.environ.get('HSH_MLS_WIDTH', '2048'))
MLS_BYTES = int(os.environ.get('HSH_MLS_BYTES', str(1000 * 1024)))


def make_mls(src, dst):
    """MLS copy: MLS_WIDTH px on the long side, the best JPEG quality that stays under MLS_BYTES."""
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(1.0, MLS_WIDTH / max(h, w))
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    lo, hi, best = 60, 95, None
    while lo <= hi:
        q = (lo + hi) // 2
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if len(buf) <= MLS_BYTES:
            best, lo = buf, q + 1
        else:
            hi = q - 1
    if best is None:
        ok, best = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 60])
    with open(dst, 'wb') as fh:
        fh.write(best.tobytes())


# company tag in delivery names: "5310 Zelzah Ave- HsHProd-7" / "... - CR8LA-7"
NAME_TAGS = {'hsh': os.environ.get('NAME_TAG_HSH', 'HsHProd'), 'cr8la': os.environ.get('NAME_TAG_CR8LA', 'CR8LA')}


def name_tag(account):
    return NAME_TAGS.get(account or 'hsh', NAME_TAGS['hsh'])


EDIT_PREVIEW_WIDTH = 1600


def write_edit_preview(d, name, rgb):
    """The image the QC editor works on in the browser (same look as the full photo)."""
    h, w = rgb.shape[:2]
    sw = min(EDIT_PREVIEW_WIDTH, w)
    small = cv2.resize(rgb, (sw, max(1, round(h * sw / w))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(d, 'preview', name + '_edit.jpg'), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])


def fetch_delivered(store, job, name, dbx):
    """Revision of a delivered photo: bring the HIGH RESOLUTION file back from Dropbox as the
    starting point (only if it is no longer on the server)."""
    d = store.dir(job['id'])
    out_p = os.path.join(d, 'out', name + '.jpg')
    if os.path.exists(out_p) or not job.get('dropbox_dest'):
        return
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    dbx.download_path(f"{job['dropbox_dest']}/HIGH RESOLUTION/{name}.jpg", out_p)
    orig_p = os.path.join(d, 'orig', name + '.jpg')
    if os.path.exists(orig_p):
        os.remove(orig_p)


def apply_adjustments(store, job, name, settings):
    """Apply QC slider settings to one photo, always starting from the original edit (so
    adjusting again never stacks on earlier adjustments). Keeps the original in orig/."""
    d = store.dir(job['id'])
    out_p = os.path.join(d, 'out', name + '.jpg')
    orig_p = os.path.join(d, 'orig', name + '.jpg')
    s = adjust.clean(settings)
    if not os.path.exists(orig_p):
        if not s:
            return s
        os.makedirs(os.path.dirname(orig_p), exist_ok=True)
        shutil.copy2(out_p, orig_p)
    src = cv2.imread(orig_p, cv2.IMREAD_COLOR)
    if src is None:
        raise RuntimeError('The edited photo is no longer on the server.')
    rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
    del src
    res = adjust.apply(rgb, s) if s else rgb
    tmp = out_p + '.tmp.jpg'
    cv2.imwrite(tmp, cv2.cvtColor(res, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    os.replace(tmp, out_p)
    h, w = res.shape[:2]
    pw = min(1200, w)
    small = cv2.resize(res, (pw, max(1, round(h * pw / w))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(d, 'preview', name + '_after.jpg'), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    zp = os.path.join(d, 'photos.zip')
    if os.path.exists(zp):
        os.remove(zp)
    if not s:  # back to the original: no need to keep a second copy
        os.remove(orig_p)
    return s
