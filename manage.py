"""
Command-line dataset management (useful for very large local files you don't want to upload
through the browser).

    python manage.py list
    python manage.py add "All_Beauty.jsonl 2" meta_All_Beauty.jsonl     # registered in place, not copied
    python manage.py remove <dataset id>

New datasets are parsed and indexed the next time the server starts (or after any upload/delete in the UI).
"""
import os
import sys

import ingest


def main(argv):
    if not argv or argv[0] not in ('list', 'add', 'remove'):
        print(__doc__)
        return 1
    cmd, args = argv[0], argv[1:]
    if cmd == 'list':
        for e in ingest.load_registry():
            print(f"{e['id']}  {e['status']:<8} {str(e['kind']):<10} {e['rows']:>7} rows  {e['name']}")
    elif cmd == 'add':
        for path in args:
            if not os.path.isfile(path):
                print(f'Not a file: {path}')
                continue
            e = ingest.register_file(path, copy=False)
            print(f"Registered {e['name']} as {e['id']} (parsed on next build)")
    elif cmd == 'remove':
        for ds_id in args:
            print(f"{ds_id}: {'removed' if ingest.remove_dataset(ds_id) else 'not found'}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
