"""Pawn backups: full archives of the database, S3 buckets and local state.

See docs/BACKUP.md. Entry points: :func:`run.run_backup`,
:func:`restore.restore_archive`, :func:`archive.verify_archive` and the
``backup.cron`` loop in :mod:`loop`.
"""
