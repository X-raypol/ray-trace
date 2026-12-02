'''This module collects utilities for the RedSpx notebooks.'''
import logging
import re
import subprocess
import sys

from IPython.display import Markdown, display

__all__ = ['display_header']

class DisableLogger():
    def __enter__(self):
       logging.disable(logging.CRITICAL)
    def __exit__(self, a, b, c):
       logging.disable(logging.NOTSET)


reexp = re.compile(r"(?P<version>[\d.dev]+[\d]+)[+]?(g(?P<gittag>\w+))?[.]?(d(?P<dirtydate>[\d]+))?")


def parse_git_scm_version(version):
    ver = reexp.match(version)
    assert ver is not None, "Version string does not match expected format"
    v = ver.group('version')
    if ver.group("gittag") is not None:
        v += ' (commit hash: ' + ver.group('gittag') + ')'
    if ver.group("dirtydate") is not None:
        v += ' (Date of dirty version: ' + ver.group('dirtydate') + ')'
    return v


def get_marxs_status():
    try:
        from marxs import __version__
    except ImportError:
        return 'MARXS cannot be imported. No version information is available.'
    return "MARXS ray-trace code version " + parse_git_scm_version(__version__)


def get_nb_status(filename):
    try:
        gitlog = subprocess.check_output(['git',  'log', '-1', '--use-mailmap',
                                          '--format=medium',  '--', filename])
        gitlog = gitlog.decode(sys.stdout.encoding)
    except subprocess.CalledProcessError:
        return '''git is not installed or notebook was run outside of git version control.
        No versioning information can be displayed.'''

    if len(gitlog) == 0:
        return f"""file: {filename} not found in repository (path missing or new file not yet committed?).
        No versioning information can be displayed."""
    else:
        gitlog = gitlog.split('\n')
        out = f"""Last revision in version control:

- {gitlog[0]}
- {gitlog[1]}
- {gitlog[2]}
"""
        modifiedfiles = subprocess.check_output(['git', 'ls-files', '-m'])
        modifiedfiles = modifiedfiles.decode(sys.stdout.encoding)
        if filename in modifiedfiles:
            out = out + '''
**The version shown here is modified compared to the last committed revision.**

            '''
    return out


def revision_status(filename, status=None):
    if status is None:
        statusstring = ''
    else:
        statusstring = ': *{}*'.format(status)
    out='### Revision status{}\n'.format(statusstring)

    out = out + '''{nbstatus}

This document is git version controlled. The repository is available at https://github.com/X-raypol/ray-trace.
See git commit log for full revision history.

Code was last run with:

- {marxs}
'''.format(nbstatus=get_nb_status(filename),
           marxs=get_marxs_status())
    return Markdown(out)


def display_header(filename, status=None):
    display(revision_status(filename, status=status))
