"""Moves the property's ClickUp photo task along when the app has delivered the photos.

Needs CLICKUP_TOKEN (a ClickUp personal API token) in Railway. Without it nothing happens."""
import os
import re
import requests

API = 'https://api.clickup.com/api/v2'
TEAM = os.environ.get('CLICKUP_TEAM', '2298040')
SPACE = os.environ.get('CLICKUP_SPACE', '4293781')
DONE_STATUS = os.environ.get('CLICKUP_DONE_STATUS', 'done - ready for review')
# statuses a photo task can be in while it waits for / goes through editing
LOOK_IN = [s.strip() for s in os.environ.get(
    'CLICKUP_LOOK_IN', 'uploads completed,in-progess,revisions,to do,uploads in progress').split(',') if s.strip()]
NOT_PHOTO = re.compile(r'\b(VD|VIDEO|REEL|MATTERPORT|ZILLOW|FLOORPLAN|VIRTUAL STAGE|WEBSITE|INTRO|OUTRO)\b', re.I)


def configured():
    return bool(os.environ.get('CLICKUP_TOKEN'))


def _h():
    return {'Authorization': os.environ['CLICKUP_TOKEN'], 'Content-Type': 'application/json'}


def _norm(s):
    return re.sub(r'[^a-z0-9]+', ' ', (s or '').lower()).strip()


def find_photo_task(street):
    """The photo task of a property: name starts with the street ("12035 Magnolia Blvd, ... - PH")
    and is not a video/reel/matterport task. Returns (task, note)."""
    key = _norm(street)
    if not key:
        return None, 'no street'
    found = []
    page = 0
    while page < 30:
        params = [('page', page), ('space_ids[]', SPACE), ('subtasks', 'true')] + [('statuses[]', s) for s in LOOK_IN]
        r = requests.get(f'{API}/team/{TEAM}/task', headers=_h(), params=params, timeout=30)
        r.raise_for_status()
        tasks = r.json().get('tasks', [])
        for t in tasks:
            name = t.get('name', '')
            head = _norm(name.split(',')[0].split(' - ')[0])
            if head == key and not NOT_PHOTO.search(name.split(' - ', 1)[-1] if ' - ' in name else ''):
                found.append(t)
        if len(tasks) < 100:
            break
        page += 1
    if not found:
        return None, f'no photo task found for "{street}"'
    if len(found) > 1:
        return None, f'{len(found)} photo tasks match "{street}" - not changed'
    return found[0], ''


def mark_ready(street, note=''):
    """Set the property's photo task to DONE_STATUS (and leave a short comment). Returns a message."""
    if not configured():
        return 'ClickUp not connected (no CLICKUP_TOKEN)'
    task, why = find_photo_task(street)
    if not task:
        return f'ClickUp: {why}'
    r = requests.put(f'{API}/task/{task["id"]}', headers=_h(), json={'status': DONE_STATUS}, timeout=30)
    if r.status_code != 200:
        return f'ClickUp: could not change status ({r.status_code} {r.text[:120]})'
    if note:
        requests.post(f'{API}/task/{task["id"]}/comment', headers=_h(), json={'comment_text': note}, timeout=30)
    return f'ClickUp: "{task["name"]}" moved to "{DONE_STATUS}"'
