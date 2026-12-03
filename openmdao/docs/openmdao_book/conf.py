"""Sphinx configuration for OpenMDAO documentation."""

import inspect
import os
import re
import subprocess
import sys

import openmdao

project = 'OpenMDAO'
author = 'The OpenMDAO Development Team'
copyright = '2026, OpenMDAO Development Team'
root_doc = 'index'

extensions = [
    'myst_nb',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.linkcode',
    'sphinx_sitemap',
    'numpydoc',
    'sphinxcontrib.bibtex',
    'sphinx_copybutton',
    'sphinx_design',
]

# MyST / myst-nb settings
myst_enable_extensions = [
    'amsmath',
    'colon_fence',
    'dollarmath',
    'linkify',
    'substitution',
]

# Do not re-execute notebooks; use the pre-executed outputs from papermill
nb_execution_mode = 'off'
nb_output_stderr = 'show'

# Build identity: which commit/version these docs were built from.
# Set by the CI publish step; falls back to the local HEAD commit and
# a 'latest' version for local builds (e.g. `pixi run docs`).
GITHUB_REPO_URL = 'https://github.com/OpenMDAO/OpenMDAO'


def _default_pages_base_url():
    """Derive the GitHub Pages URL from the 'origin' remote, else use upstream's."""
    upstream = 'https://openmdao.github.io/OpenMDAO/'
    try:
        url = subprocess.run(  # nosec: trusted, fixed argv
            ['git', 'remote', 'get-url', 'origin'],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return upstream
    match = re.search(r'github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$', url)
    if not match:
        return upstream
    return f'https://{match.group(1).lower()}.github.io/{match.group(2)}/'


# Overridable so a local build can point the switcher at a local preview server
# instead of the real gh-pages site (see publish_docs.py --out-dir). When unset it
# is derived from the 'origin' remote so a fork's docs use the fork's own Pages site.
# This must match the base URL publish_docs.py uses for switcher.json.
GITHUB_PAGES_BASE_URL = os.environ.get('OPENMDAO_DOCS_BASE_URL') or _default_pages_base_url()


def _get_docs_commit():
    commit = os.environ.get('OPENMDAO_DOCS_COMMIT')
    if commit:
        return commit
    try:
        result = subprocess.run(  # nosec: trusted, fixed argv
            ['git', 'rev-parse', 'HEAD'],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'master'


_DOCS_COMMIT = _get_docs_commit()
_DOCS_VERSION = os.environ.get('OPENMDAO_DOCS_VERSION', 'latest')

# Theme
html_theme = 'om-theme'
html_theme_path = ['.']   # om-theme/ lives in the same directory as conf.py
html_static_path = ['_static']
html_theme_options = {
    'navigation_with_keys': False,
    'navbar_end': ['version-switcher', 'navbar-icon-links'],
    'icon_links': [
        {
            'name': 'GitHub',
            'url': GITHUB_REPO_URL,
            'icon': 'fa-brands fa-github',
            'type': 'fontawesome',
        },
    ],
    'switcher': {
        'json_url': f'{GITHUB_PAGES_BASE_URL}switcher.json',
        'version_match': _DOCS_VERSION,
    },
}

# Site settings
html_baseurl = f'{GITHUB_PAGES_BASE_URL}{_DOCS_VERSION}/'
html_logo = 'OpenMDAO_Logo.png'
html_extra_path = []

# GitHub buttons
html_context = {
    'github_url': GITHUB_REPO_URL,
    'github_repo': 'OpenMDAO',
    'github_user': 'OpenMDAO',
    'github_version': _DOCS_COMMIT,
    'doc_path': 'openmdao/docs/openmdao_book',
}


def linkcode_resolve(domain, info):
    """
    Resolve a Python object to its source location on GitHub, for sphinx.ext.linkcode.

    Links point at the exact commit this build was run against (``_DOCS_COMMIT``)
    rather than a branch, so the highlighted lines always match what's on the page.

    Parameters
    ----------
    domain : str
        The domain of the object (only 'py' is handled).
    info : dict
        Information about the object, with 'module' and 'fullname' keys.

    Returns
    -------
    str or None
        The GitHub URL for the object's source, or None if it can't be resolved.
    """
    if domain != 'py' or not info['module']:
        return None

    obj = sys.modules.get(info['module'])
    if obj is None:
        return None
    for part in info['fullname'].split('.'):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None

    if isinstance(obj, property):
        obj = obj.fget
    obj = inspect.unwrap(obj) if callable(obj) else obj

    try:
        filename = inspect.getsourcefile(obj)
        source, lineno = inspect.getsourcelines(obj)
    except (TypeError, OSError):
        return None
    if filename is None:
        return None

    # Anchor on the imported openmdao package itself (not conf.py's own path),
    # since the build driver copies openmdao_book/ into _executed_book/ before
    # running Sphinx, which would otherwise throw off a path-counting approach.
    repo_root = os.path.dirname(os.path.dirname(os.path.realpath(openmdao.__file__)))
    filename = os.path.realpath(filename)
    if not filename.startswith(repo_root + os.sep):
        return None
    relpath = os.path.relpath(filename, repo_root).replace(os.sep, '/')

    start = lineno
    end = lineno + len(source) - 1
    return f'{GITHUB_REPO_URL}/blob/{_DOCS_COMMIT}/{relpath}#L{start}-L{end}'


# BibTeX
bibtex_bibfiles = ['references.bib']

# Sitemap
sitemap_filename = 'sitemap.xml'

# Autodoc / autosummary
autosummary_generate = True
numpydoc_class_members_toctree = False
suppress_warnings = ['autodoc', 'autodoc.import_object']
autodoc_default_options = {
    'members': True,
    'undoc-members': False,
    'inherited-members': False,
    'show-inheritance': True,
}

# Exclude patterns
exclude_patterns = [
    '_build',
    'Thumbs.db',
    '.DS_Store',
    '**/.ipynb_checkpoints',
    'template.ipynb',
]

# This tells myst to create "heading anchors" for first and second-level
# markdown headings (i.e. for both `# Title` and `## SubTitle`) that can be
# referenced (eg `[reference](/path/to/notebook.ipynb##subtitle)).
myst_heading_anchors = 2
