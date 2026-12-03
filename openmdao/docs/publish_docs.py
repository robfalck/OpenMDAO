"""
Publish OpenMDAO documentation to the gh-pages branch under a versioned subdirectory.

Layout produced on gh-pages:
    /                  index.html that redirects to /latest/
    /switcher.json     machine-readable version list, consumed by the live
                        pydata-sphinx-theme navbar dropdown baked into every doc
                        page (see openmdao_book/conf.py)
    /archive/          static index of releases that are not (or no longer) hosted
                        here, each linking to that release's GitHub Releases page
    /latest/           build from tip of master, refreshed on every merge to master
    /X.Y.Z/            one directory per release tag, while it is both:
                         (a) >= MIN_SWITCHER_VERSION (see below), and
                         (b) within MAX_TAG_AGE of the latest stable release

Usage:
    # Publish the current HTML build as the "latest" (tip-of-master) version.
    # Also sweeps existing tag directories and evicts anything more than
    # MAX_TAG_AGE older than the latest stable release — this is meant to run
    # on every merge to master.
    python publish_docs.py --kind latest --html-dir _executed_book/_build/html

    # Publish as a release tag (no eviction sweep)
    python publish_docs.py --kind tag --tag 3.45.2 --html-dir _executed_book/_build/html

    # Local preview without touching git (writes a full site tree to a directory)
    python publish_docs.py --kind latest --html-dir _executed_book/_build/html \
                           --out-dir /tmp/ghp-preview --dry-run

Design notes:
    - Modeled on Aviary's publish_docs.py (itself modeled on OpenMDAO's earlier
      upload_doc_version.py), which checks out a local worktree of gh-pages,
      drops in the new subdir, and pushes it, so every other subdirectory that
      already exists on gh-pages is preserved across publishes.
    - "Stable" release = tag whose PEP 440 version has no pre/dev/local component
      (no -rc, -a, -b, -dev, +local). The newest stable release is marked
      "preferred" in switcher.json (pydata-sphinx-theme's "you're not on the
      preferred version" banner), separately from /latest/, which always tracks
      tip-of-master rather than the newest release.
    - OpenMDAO tags are bare "X.Y.Z" (no "v" prefix), unlike Aviary's "vX.Y.Z".
    - Releases older than MIN_SWITCHER_VERSION predate the dropdown-capable Sphinx
      build and are intentionally never hosted on gh-pages at all (no rebuild
      attempted for them). Releases that *were* hosted but are now more than
      MAX_TAG_AGE older than the latest stable release are evicted by the
      --kind latest eviction sweep: their directory's contents are replaced
      with a small redirect stub pointing at archive/, rather than being
      deleted outright, so old bookmarked links don't just 404. Either way,
      they end up listed only on archive/index.html, pointing at that
      release's GitHub Releases page, where the
      ``openmdao-<tag>-docs.tar.gz`` asset can still be downloaded and served
      locally.
    - The eviction window is anchored to the latest *stable* release's own tag
      date, not wall-clock "now" — so if the release cadence slows down, docs
      don't get evicted out from under a version just because real time kept
      passing with nothing newer to supersede it.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from packaging.version import InvalidVersion, Version

SAFE_SUBDIR_RE = re.compile(r'^[A-Za-z0-9._-]+$')

UPSTREAM_PAGES_BASE_URL = 'https://openmdao.github.io/OpenMDAO/'


def default_pages_base_url(remote='origin', repo_root=None):
    """
    Derive the GitHub Pages base URL from the URL of a git remote.

    Parameters
    ----------
    remote : str
        Name of the git remote, e.g. 'origin' or 'upstream'.
    repo_root : str or Path or None
        Directory to run git in (default: cwd).

    Returns
    -------
    str
        The Pages URL (with trailing slash) for the remote's GitHub owner and repository,
        or the upstream OpenMDAO URL if the remote is missing or not a GitHub remote.
    """
    try:
        url = subprocess.run(
            ['git', 'remote', 'get-url', remote], cwd=repo_root, check=True,
            capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return UPSTREAM_PAGES_BASE_URL
    match = re.search(r'github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$', url)
    if not match:
        return UPSTREAM_PAGES_BASE_URL
    return f'https://{match.group(1).lower()}.github.io/{match.group(2)}/'


# Overridable so a local preview (--out-dir + `python -m http.server`) can point
# the generated switcher.json at the local server instead of the real gh-pages
# site. When unset, main() derives it from the URL of the --remote git remote so
# that publishing to a fork links to the fork's own Pages site. It must match
# the OPENMDAO_DOCS_BASE_URL used for the doc build itself (see openmdao_book/conf.py,
# which derives it from 'origin' when unset) or the version dropdown will not resolve.
GITHUB_PAGES_BASE_URL = os.environ.get('OPENMDAO_DOCS_BASE_URL', UPSTREAM_PAGES_BASE_URL)
GITHUB_RELEASES_URL = 'https://github.com/OpenMDAO/OpenMDAO/releases/tag'
GITHUB_RELEASE_DOWNLOAD_URL = 'https://github.com/OpenMDAO/OpenMDAO/releases/download'

# The first release tag built with the dropdown-capable Sphinx/papermill pipeline.
# Tags older than this are never published to gh-pages (see module docstring).
MIN_SWITCHER_VERSION = Version('3.45.0')

# The oldest release that has a docs archive (a docs tarball attached to its GitHub
# Release). Older tags are not listed on the archive page or in the switcher at all.
MIN_ARCHIVE_VERSION = Version('3.33.0')

# How long a release tag's docs stay live on gh-pages before the --kind latest
# eviction sweep replaces them with a redirect stub to archive/.
MAX_TAG_AGE = timedelta(days=365 * 2)

EVICTED_MARKER = '.evicted'

REDIRECT_STUB_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=../archive/">
<title>Moved to archive</title>
</head>
<body>
<p>These docs are no longer hosted here. They have moved to the
<a href="../archive/">documentation archive</a>.</p>
</body>
</html>
'''


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def _run(cmd, cwd=None, check=True, capture=False):
    """Run a subprocess command, echoing it for CI logs."""
    print(f'$ {" ".join(cmd)}' + (f'   (cwd={cwd})' if cwd else ''))
    if capture:
        result = subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True)
        return result.stdout.strip()
    subprocess.run(cmd, cwd=cwd, check=check)
    return None


def get_release_tags(repo_root, extra_tags=()):
    """
    Return release tags sorted newest-first, filtered to PEP 440-parseable ones.

    `extra_tags` are additional tag names to include even if `git tag -l` did
    not surface them (e.g. the `--tag` argument the user just asked us to
    publish, which is always relevant regardless of what git thinks).
    """
    out = _run(['git', 'tag', '-l', '*.*.*'], cwd=repo_root, capture=True)
    raw = {t for t in out.split() if t} | set(extra_tags)
    print(f'  discovered {len(raw)} candidate tag(s): {sorted(raw)}')

    parsed = []
    for t in raw:
        try:
            v = Version(t)
        except InvalidVersion:
            print(f'  skipping unparseable tag: {t}')
            continue
        parsed.append((v, t))

    parsed.sort(key=lambda p: p[0], reverse=True)
    return parsed  # list of (Version, "X.Y.Z")


def get_tag_date(repo_root, tag):
    """Return the timezone-aware commit date the given tag points at."""
    out = _run(['git', 'log', '-1', '--format=%aI', tag], cwd=repo_root, capture=True)
    return datetime.fromisoformat(out)


def pick_latest_stable(parsed_tags):
    """Return the tag string of the highest stable release, or None."""
    for v, tag in parsed_tags:
        if v.is_prerelease or v.is_devrelease or v.local:
            continue
        return tag
    return None


# ---------------------------------------------------------------------------
# Eviction of aged-out release tags
# ---------------------------------------------------------------------------


def get_eviction_reference_date(repo_root, latest_stable):
    """
    Return the date eviction ages are measured against.

    This is the latest *stable* release's own tag date, not wall-clock "now" —
    so if the release cadence slows down, docs don't get evicted out from
    under a version just because real time kept passing with nothing newer to
    supersede it. Falls back to the current time if there's no stable release
    yet (e.g. a brand-new fork with no tags).

    Parameters
    ----------
    repo_root : Path
        Repo root, used to look up the release's commit date.
    latest_stable : str or None
        Tag name of the latest stable release, or None if there isn't one.

    Returns
    -------
    datetime
        The reference date to measure MAX_TAG_AGE against.
    """
    if latest_stable:
        return get_tag_date(repo_root, latest_stable)
    return datetime.now(timezone.utc)


def evict_expired_tags(root, repo_root, parsed_tags, reference_date):
    """
    Replace any gh-pages tag directory older than MAX_TAG_AGE with a redirect stub.

    Only tags that are currently live (directory present, not already a stub)
    are considered. Called only from the --kind latest (merge-to-master) path.

    Parameters
    ----------
    root : Path
        Root of the gh-pages site tree (worktree or --out-dir tree).
    repo_root : Path
        Repo root, used to look up each tag's commit date.
    parsed_tags : list of (Version, str)
        All known release tags, as returned by get_release_tags.
    reference_date : datetime
        Age is measured back from this date (see get_eviction_reference_date).

    Returns
    -------
    list of str
        Tag names that were evicted during this call.
    """
    evicted = []
    for v, tag in parsed_tags:
        if v < MIN_SWITCHER_VERSION:
            continue
        tag_dir = root / tag
        if not tag_dir.is_dir() or (tag_dir / EVICTED_MARKER).exists():
            continue
        if reference_date - get_tag_date(repo_root, tag) <= MAX_TAG_AGE:
            continue

        print(f'  evicting {tag} (more than {MAX_TAG_AGE.days} days before the latest release)')
        shutil.rmtree(tag_dir)
        tag_dir.mkdir()
        (tag_dir / 'index.html').write_text(REDIRECT_STUB_HTML)
        (tag_dir / EVICTED_MARKER).write_text('')
        evicted.append(tag)
    return evicted


def get_archived_tags(root, parsed_tags):
    """
    Return the tags that belong on the archive page and in the switcher as archived.

    These are tags at or above MIN_ARCHIVE_VERSION that are not currently hosted under `root`.

    Parameters
    ----------
    root : Path
        Root of the site tree.
    parsed_tags : list of (Version, str)
        All release tags, newest first.

    Returns
    -------
    list of str
        Archived tag names, newest first.
    """
    return [tag for v, tag in parsed_tags if v >= MIN_ARCHIVE_VERSION and not _is_live(root, tag)]


def _is_live(root, tag):
    """Return True if `tag` has a currently-hosted (non-stub) directory under root."""
    tag_dir = root / tag
    return tag_dir.is_dir() and not (tag_dir / EVICTED_MARKER).exists()


# ---------------------------------------------------------------------------
# switcher.json + root redirect + archive page
# ---------------------------------------------------------------------------


def build_switcher_json(root, parsed_tags, latest_stable):
    """
    Build the switcher.json payload for the pydata-sphinx-theme navbar switcher.

    The payload is a flat list of {name?, version, url, preferred?} entries, in
    the schema pydata-sphinx-theme's version-switcher component expects. We only
    link a hosted release tag only if it is currently live under `root` (see
    _is_live), so the switcher never links to a 404 or a redirect stub. Releases
    that are not hosted (and are at least MIN_ARCHIVE_VERSION) get an '(archived)'
    entry linking to their GitHub Releases page, and the trailing archive entry
    always points at the (always-present) archive/ page.
    """
    entries = []
    if (root / 'latest').is_dir():
        entries.append({
            'name': 'latest', 'version': 'latest', 'url': f'{GITHUB_PAGES_BASE_URL}latest/',
        })

    for v, tag in parsed_tags:
        if v < MIN_SWITCHER_VERSION or not _is_live(root, tag):
            continue
        entry = {'version': tag, 'url': f'{GITHUB_PAGES_BASE_URL}{tag}/'}
        if tag == latest_stable:
            entry['name'] = f'{tag} (stable)'
            entry['preferred'] = True
        entries.append(entry)

    # Releases that are not hosted here: link each to its GitHub Releases page
    # (where the docs tarball asset lives) so any past release can be picked.
    for tag in get_archived_tags(root, parsed_tags):
        entries.append({
            'name': f'{tag} (archived)', 'version': tag, 'url': f'{GITHUB_RELEASES_URL}/{tag}',
        })

    entries.append({
        'name': 'Older releases (archive)',
        'version': 'archive',
        'url': f'{GITHUB_PAGES_BASE_URL}archive/',
    })
    return entries


LANDING_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OpenMDAO Documentation</title>
<meta http-equiv="refresh" content="0; url=latest/">
<link rel="canonical" href="latest/">
<script>window.location.replace('latest/' + window.location.hash);</script>
</head>
<body>
<p>Redirecting to the <a href="latest/">latest documentation</a>.</p>
</body>
</html>
'''


def build_archive_html(archived_tags):
    """
    Build the static archive/index.html listing releases that are not hosted on gh-pages.

    This covers both releases older than MIN_SWITCHER_VERSION (never hosted)
    and releases that were hosted but have since been evicted for being older
    than MAX_TAG_AGE. Each entry links to that release's GitHub Releases page
    and directly to its ``openmdao-<tag>-docs.tar.gz`` asset, which can be
    downloaded and served locally.

    Parameters
    ----------
    archived_tags : list of str
        Release tag names not currently hosted on gh-pages, newest first.

    Returns
    -------
    str
        The rendered HTML page.
    """
    items = '\n'.join(
        f'  <li><a href="{GITHUB_RELEASES_URL}/{tag}">{tag}</a>'
        f' (<a href="{GITHUB_RELEASE_DOWNLOAD_URL}/{tag}/openmdao-{tag}-docs.tar.gz">'
        f'download docs</a>)</li>'
        for tag in archived_tags
    ) or '  <li class="empty">No archived releases yet.</li>'

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OpenMDAO Documentation Archive</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                     "Helvetica Neue", Arial, sans-serif;
         max-width: 720px; margin: 3rem auto; padding: 0 1.25rem;
         line-height: 1.6; }}
  code {{ padding: 0.1rem 0.3rem; border-radius: 4px; background: #eee; }}
  .empty {{ color: #999; font-style: italic; }}
  @media (prefers-color-scheme: dark) {{
    body {{ background: #14161a; color: #e6e6e6; }}
    code {{ background: #2a2d33; }}
  }}
</style>
</head>
<body>
<h1>Archived Documentation</h1>
<p>These releases either predate OpenMDAO's documentation moving to GitHub Pages,
or have aged out of being hosted here (releases stay hosted for about two years
after the latest release). Each one still has its built docs attached as a
<code>openmdao-&lt;version&gt;-docs.tar.gz</code> asset on its GitHub Releases
page. Download and extract it, then serve it locally, e.g.:</p>
<pre><code>tar -xzf openmdao-&lt;version&gt;-docs.tar.gz
python -m http.server -d openmdao-&lt;version&gt;-docs 8000</code></pre>
<p>then open <a href="http://localhost:8000">http://localhost:8000</a>.</p>
<h3>Archived releases</h3>
<ul>
{items}
</ul>
<p><a href="../">Back to current documentation</a></p>
</body>
</html>
'''


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def _validate_subdir(name):
    if not SAFE_SUBDIR_RE.match(name):
        raise ValueError(f'Refusing to use unsafe subdir name: {name!r}')


def _copy_html_into(root, subdir, html_dir):
    """Replace root/subdir with a fresh copy of html_dir."""
    _validate_subdir(subdir)
    dest = root / subdir
    if dest.exists():
        print(f'  removing existing {dest}')
        shutil.rmtree(dest)
    print(f'  copying {html_dir} -> {dest}')
    # .doctrees is Sphinx's pickled build cache: ~2/3 of a local build's size and
    # useless for serving. (CI artifacts already omit it as a hidden directory.)
    shutil.copytree(html_dir, dest, ignore=shutil.ignore_patterns('.doctrees'))


def _write_site_metadata(root, parsed_tags, latest_stable):
    """Write switcher.json, index.html, archive/index.html, .nojekyll."""
    switcher = build_switcher_json(root, parsed_tags, latest_stable)

    switcher_path = root / 'switcher.json'
    switcher_path.write_text(json.dumps(switcher, indent=2) + '\n')
    print(f'  wrote {switcher_path}  ({len(switcher)} entries)')

    (root / 'index.html').write_text(LANDING_HTML)
    print(f'  wrote {root / "index.html"}')

    archived_tags = get_archived_tags(root, parsed_tags)
    archive_dir = root / 'archive'
    archive_dir.mkdir(exist_ok=True)
    (archive_dir / 'index.html').write_text(build_archive_html(archived_tags))
    print(f'  wrote {archive_dir / "index.html"}  ({len(archived_tags)} archived releases)')

    nojekyll = root / '.nojekyll'
    if not nojekyll.exists():
        nojekyll.write_text('')
        print(f'  wrote {nojekyll}')


# ---------------------------------------------------------------------------
# Publish modes
# ---------------------------------------------------------------------------


def publish_to_worktree(
    repo_root, html_dir, subdir, run_eviction, parsed_tags, latest_stable, dry_run, commit_message,
    remote='origin'
):
    """
    Check out gh-pages in a worktree, drop in the subdir, refresh metadata, commit, push.

    The gh-pages branch is fetched from and pushed to the git remote named by `remote`.
    """
    with tempfile.TemporaryDirectory(prefix='ghp-worktree-') as tmp:
        worktree = Path(tmp) / 'gh-pages'

        # Drop registrations of worktrees whose directories no longer exist (e.g. from an
        # earlier interrupted run). Otherwise a stale entry can still claim the gh-pages
        # branch and make git refuse to check it out again.
        _run(['git', 'worktree', 'prune'], cwd=repo_root)

        # gh-pages might not exist on the remote yet. Try to fetch; if that
        # fails, reuse a local gh-pages branch from an earlier local-only
        # publish if there is one, otherwise create a fresh orphan branch.
        try:
            _run(['git', 'fetch', remote, 'gh-pages'], cwd=repo_root)
            # Detached on purpose: this never touches (or conflicts with) a local gh-pages
            # branch that may be checked out in another worktree. The push below targets
            # the remote branch explicitly via HEAD:gh-pages.
            _run(
                ['git', 'worktree', 'add', '--detach', str(worktree), f'{remote}/gh-pages'],
                cwd=repo_root,
            )
        except subprocess.CalledProcessError:
            has_local_branch = bool(
                _run(['git', 'branch', '--list', 'gh-pages'], cwd=repo_root, capture=True)
            )
            if has_local_branch:
                print('  no remote gh-pages; reusing existing local gh-pages branch')
                _run(['git', 'worktree', 'add', str(worktree), 'gh-pages'], cwd=repo_root)
            else:
                print('  gh-pages branch not found; creating a fresh orphan branch')
                _run(['git', 'worktree', 'add', '--detach', str(worktree), 'HEAD'], cwd=repo_root)
                _run(['git', 'checkout', '--orphan', 'gh-pages'], cwd=worktree)
                # Empty the working tree so the orphan branch starts clean.
                for entry in worktree.iterdir():
                    if entry.name == '.git':
                        continue
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()

        try:
            if subdir:
                _copy_html_into(worktree, subdir, html_dir)
            if run_eviction:
                reference_date = get_eviction_reference_date(repo_root, latest_stable)
                evict_expired_tags(worktree, repo_root, parsed_tags, reference_date)
            _write_site_metadata(worktree, parsed_tags, latest_stable)

            _run(['git', 'add', '-A'], cwd=worktree)
            # Skip commit if nothing actually changed.
            status = _run(['git', 'status', '--porcelain'], cwd=worktree, capture=True)
            if not status:
                print('  no changes to commit')
                return

            # --no-verify: this branch only ever holds generated static site
            # content, never source code, so the main repo's pre-commit hooks
            # (which the worktree inherits since hooks are repo-wide) don't
            # apply here and would otherwise fail looking for their own config.
            _run(['git', 'commit', '--no-verify', '-m', commit_message], cwd=worktree)

            if dry_run:
                print('  --dry-run: skipping git push')
            else:
                _run(['git', 'push', remote, 'HEAD:gh-pages'], cwd=worktree)
        finally:
            # Always release the worktree so the temp dir can be cleaned.
            # We swallow only expected filesystem/subprocess failures here so
            # cleanup can't mask a real error from the try-block above.
            # `check=False` already prevents non-zero git exits from raising;
            # what's left is git-binary-missing (OSError) and defensive cover
            # for CalledProcessError in case `check=False` is ever removed.
            try:
                _run(
                    ['git', 'worktree', 'remove', '--force', str(worktree)],
                    cwd=repo_root,
                    check=False,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f'  (worktree cleanup warning: {exc})')


def publish_to_outdir(out_dir, repo_root, html_dir, subdir, run_eviction, parsed_tags,
                       latest_stable):
    """Assemble the full site tree in a plain directory (no git)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if subdir:
        _copy_html_into(out_dir, subdir, html_dir)
    if run_eviction:
        reference_date = get_eviction_reference_date(repo_root, latest_stable)
        evict_expired_tags(out_dir, repo_root, parsed_tags, reference_date)
    _write_site_metadata(out_dir, parsed_tags, latest_stable)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv):
    """
    Parse command-line arguments.

    Parameters
    ----------
    argv : list of str or None
        Argument list to parse, or None to use sys.argv.

    Returns
    -------
    argparse.Namespace
        The parsed arguments.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument(
        '--kind',
        choices=['latest', 'tag', 'metadata'],
        required=True,
        help="'latest' publishes to /latest/ and evicts aged-out tags; "
        "'tag' publishes to /<tag>/; 'metadata' only regenerates switcher.json, the root "
        "redirect and the archive page, without adding any docs.",
    )
    ap.add_argument('--tag', help='Tag name (e.g. 3.45.2). Required when --kind=tag.')
    ap.add_argument(
        '--html-dir', default=None,
        help='Path to the built HTML (e.g. openmdao/docs/_executed_book/_build/html). '
        'Required unless --kind=metadata.',
    )
    ap.add_argument(
        '--repo-root', default=None, help='Repo root (default: cwd).'
    )
    ap.add_argument(
        '--out-dir',
        default=None,
        help='Write the full site tree to this directory instead '
        'of pushing to gh-pages. Useful for local preview.',
    )
    ap.add_argument(
        '--remote',
        choices=['origin', 'upstream'],
        default='origin',
        help="Git remote whose gh-pages branch is fetched and pushed to "
        "(default: origin). Ignored when --out-dir is set.",
    )
    ap.add_argument(
        '--dry-run',
        action='store_true',
        help='Skip the final `git push`. Ignored when --out-dir is set.',
    )
    return ap.parse_args(argv)


def main(argv=None):
    """
    Build and publish the gh-pages site tree for one latest or tag build.

    Parameters
    ----------
    argv : list of str or None
        Argument list to parse, or None to use sys.argv.

    Returns
    -------
    int
        Process exit code.
    """
    args = parse_args(argv)

    if args.kind == 'tag' and not args.tag:
        print('--tag is required when --kind=tag', file=sys.stderr)
        return 2

    global GITHUB_PAGES_BASE_URL
    if 'OPENMDAO_DOCS_BASE_URL' not in os.environ:
        GITHUB_PAGES_BASE_URL = default_pages_base_url(args.remote, args.repo_root)
    print(f'  docs base URL: {GITHUB_PAGES_BASE_URL}')

    if args.kind == 'metadata':
        html_dir = None
    else:
        if not args.html_dir:
            print('--html-dir is required unless --kind=metadata', file=sys.stderr)
            return 2
        html_dir = Path(args.html_dir).resolve()
        if not html_dir.is_dir():
            print(f'HTML dir not found: {html_dir}', file=sys.stderr)
            return 2

    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path.cwd()

    # 'latest' always publishes to /latest/ (tip-of-master) and also triggers
    # the eviction sweep over existing tag directories; 'tag' only ever
    # touches its own /<tag>/ directory.
    run_eviction = args.kind == 'latest'
    if args.kind == 'latest':
        subdir = 'latest'
    elif args.kind == 'metadata':
        subdir = None
    else:
        subdir = args.tag
        try:
            tag_version = Version(args.tag)
        except InvalidVersion:
            print(f'--tag {args.tag!r} is not a valid PEP 440 version', file=sys.stderr)
            return 2
        if tag_version < MIN_SWITCHER_VERSION:
            print(
                f'--tag {args.tag!r} is older than MIN_SWITCHER_VERSION '
                f'({MIN_SWITCHER_VERSION}) and should not be published to gh-pages; '
                'it belongs on the archive page instead.',
                file=sys.stderr,
            )
            return 2
    if subdir:
        _validate_subdir(subdir)

    # If this run is publishing a specific tag, always consider that tag a
    # candidate — even if `git tag -l` on the runner didn't surface it (e.g.
    # tags weren't fetched into the checkout).
    extra = [args.tag] if args.kind == 'tag' else []
    parsed_tags = get_release_tags(repo_root, extra_tags=extra)
    latest_stable_now = pick_latest_stable(parsed_tags)

    commit_message = (
        'Refresh docs site metadata' if subdir is None else f'Publish docs for {subdir}'
    ) + (' (evict aged-out tags)' if run_eviction
                                                       else '')

    if args.out_dir:
        publish_to_outdir(
            out_dir=Path(args.out_dir).resolve(),
            repo_root=repo_root,
            html_dir=html_dir,
            subdir=subdir,
            run_eviction=run_eviction,
            parsed_tags=parsed_tags,
            latest_stable=latest_stable_now,
        )
        print(f'Local site tree written to {args.out_dir}')
        print(f'Preview with: python -m http.server -d {args.out_dir} 8000')
    else:
        publish_to_worktree(
            repo_root=repo_root,
            html_dir=html_dir,
            subdir=subdir,
            run_eviction=run_eviction,
            parsed_tags=parsed_tags,
            latest_stable=latest_stable_now,
            dry_run=args.dry_run,
            commit_message=commit_message,
            remote=args.remote,
        )
        print('Done.' + (' (dry-run)' if args.dry_run else ''))

    return 0


if __name__ == '__main__':
    sys.exit(main())
