import io
import os
from os import path as op
import shutil
import tarfile
import zipfile
import sys

import pytest

from mne import datasets, read_labels_from_annot, write_labels_to_annot
from mne.datasets import testing
from mne.datasets._fsaverage.base import _set_montage_coreg_path
from mne.datasets.utils import (_manifest_check_download, _safe_extract_zip,
                                _safe_extract_tar)

from mne.utils import (run_tests_if_main, requires_good_network, modified_env,
                       get_subjects_dir, ArgvSetter, _pl, use_log_level,
                       catch_logging, hashfunc)


subjects_dir = op.join(testing.data_path(download=False), 'subjects')


def test_datasets_basic(tmpdir):
    """Test simple dataset functions."""
    # XXX 'hf_sef' and 'misc' do not conform to these standards
    for dname in ('sample', 'somato', 'spm_face', 'testing', 'opm',
                  'bst_raw', 'bst_auditory', 'bst_resting', 'multimodal',
                  'bst_phantom_ctf', 'bst_phantom_elekta', 'kiloword',
                  'mtrf', 'phantom_4dbti',
                  'visual_92_categories', 'fieldtrip_cmc'):
        if dname.startswith('bst'):
            dataset = getattr(datasets.brainstorm, dname)
            check_name = 'brainstorm.%s' % (dname,)
        else:
            dataset = getattr(datasets, dname)
            check_name = dname
        if dataset.data_path(download=False) != '':
            assert isinstance(dataset.get_version(), str)
            assert datasets.utils.has_dataset(check_name)
        else:
            assert dataset.get_version() is None
            assert not datasets.utils.has_dataset(check_name)
        print('%s: %s' % (dname, datasets.utils.has_dataset(check_name)))
    tempdir = str(tmpdir)
    # don't let it read from the config file to get the directory,
    # force it to look for the default
    with modified_env(**{'_MNE_FAKE_HOME_DIR': tempdir, 'SUBJECTS_DIR': None}):
        assert (datasets.utils._get_path(None, 'foo', 'bar') ==
                op.join(tempdir, 'mne_data'))
        assert get_subjects_dir(None) is None
        _set_montage_coreg_path()
        sd = get_subjects_dir()
        assert sd.endswith('MNE-fsaverage-data')


def _fake_fetch_file(url, destination, print_destination=False):
    with open(destination, 'w') as fid:
        fid.write(url)


@requires_good_network
def test_downloads(tmpdir):
    """Test dataset URL handling."""
    # Try actually downloading a dataset
    path = datasets._fake.data_path(path=str(tmpdir), update_path=False)
    assert op.isfile(op.join(path, 'bar'))
    assert datasets._fake.get_version() is None


@pytest.mark.slowtest
@testing.requires_testing_data
@requires_good_network
def test_fetch_parcellations(tmpdir):
    """Test fetching parcellations."""
    this_subjects_dir = str(tmpdir)
    os.mkdir(op.join(this_subjects_dir, 'fsaverage'))
    os.mkdir(op.join(this_subjects_dir, 'fsaverage', 'label'))
    os.mkdir(op.join(this_subjects_dir, 'fsaverage', 'surf'))
    for hemi in ('lh', 'rh'):
        shutil.copyfile(
            op.join(subjects_dir, 'fsaverage', 'surf', '%s.white' % hemi),
            op.join(this_subjects_dir, 'fsaverage', 'surf', '%s.white' % hemi))
    # speed up by prenteding we have one of them
    with open(op.join(this_subjects_dir, 'fsaverage', 'label',
                      'lh.aparc_sub.annot'), 'wb'):
        pass
    datasets.fetch_aparc_sub_parcellation(subjects_dir=this_subjects_dir)
    with ArgvSetter(('--accept-hcpmmp-license',)):
        datasets.fetch_hcp_mmp_parcellation(subjects_dir=this_subjects_dir)
    for hemi in ('lh', 'rh'):
        assert op.isfile(op.join(this_subjects_dir, 'fsaverage', 'label',
                                 '%s.aparc_sub.annot' % hemi))
    # test our annot round-trips here
    kwargs = dict(subject='fsaverage', hemi='both', sort=False,
                  subjects_dir=this_subjects_dir)
    labels = read_labels_from_annot(parc='HCPMMP1', **kwargs)
    write_labels_to_annot(
        labels, parc='HCPMMP1_round',
        table_name='./left.fsaverage164.label.gii', **kwargs)
    orig = op.join(this_subjects_dir, 'fsaverage', 'label', 'lh.HCPMMP1.annot')
    first = hashfunc(orig)
    new = orig[:-6] + '_round.annot'
    second = hashfunc(new)
    assert first == second


_zip_fnames = ['foo/foo.txt', 'foo/bar.txt', 'foo/baz.txt']


def _fake_zip_fetch(url, fname, hash_):
    with zipfile.ZipFile(fname, 'w') as zipf:
        with zipf.open('foo/', 'w'):
            pass
        for fname in _zip_fnames:
            with zipf.open(fname, 'w'):
                pass


@pytest.mark.skipif(sys.version_info < (3, 6),
                    reason="writing zip files requires python3.6 or higher")
@pytest.mark.parametrize('n_have', range(len(_zip_fnames)))
def test_manifest_check_download(tmpdir, n_have, monkeypatch):
    """Test our manifest downloader."""
    monkeypatch.setattr(datasets.utils, '_fetch_file', _fake_zip_fetch)
    destination = op.join(str(tmpdir), 'empty')
    manifest_path = op.join(str(tmpdir), 'manifest.txt')
    with open(manifest_path, 'w') as fid:
        for fname in _zip_fnames:
            fid.write('%s\n' % fname)
    assert n_have in range(len(_zip_fnames) + 1)
    assert not op.isdir(destination)
    if n_have > 0:
        os.makedirs(op.join(destination, 'foo'))
        assert op.isdir(op.join(destination, 'foo'))
    for fname in _zip_fnames:
        assert not op.isfile(op.join(destination, fname))
    for fname in _zip_fnames[:n_have]:
        with open(op.join(destination, fname), 'w'):
            pass
    with catch_logging() as log:
        with use_log_level(True):
            url = hash_ = ''  # we mock the _fetch_file so these are not used
            _manifest_check_download(manifest_path, destination, url, hash_)
    log = log.getvalue()
    n_missing = 3 - n_have
    assert ('%d file%s missing from' % (n_missing, _pl(n_missing))) in log
    for want in ('Extracting missing', 'Successfully '):
        if n_missing > 0:
            assert want in log
        else:
            assert want not in log
    assert op.isdir(destination)
    for fname in _zip_fnames:
        assert op.isfile(op.join(destination, fname))


def test_safe_extract_zip(tmpdir):
    """Test Zip Slip path traversal protection."""
    dest = op.join(str(tmpdir), 'dest')
    os.makedirs(dest)

    # Valid archive extracts normally
    good_zip = op.join(str(tmpdir), 'good.zip')
    with zipfile.ZipFile(good_zip, 'w') as zf:
        zf.writestr('sub/ok.txt', b'hello')
    with zipfile.ZipFile(good_zip, 'r') as zf:
        _safe_extract_zip(zf, dest)
    assert op.isfile(op.join(dest, 'sub', 'ok.txt'))

    # Traversal and absolute paths are rejected before extraction
    for bad_name in ('../evil.txt', 'sub/../../evil.txt', '/tmp/evil.txt'):
        bad_zip = op.join(str(tmpdir), 'bad.zip')
        with zipfile.ZipFile(bad_zip, 'w') as zf:
            zf.writestr(bad_name, b'pwned')
        with zipfile.ZipFile(bad_zip, 'r') as zf:
            with pytest.raises(ValueError, match='Refusing to extract'):
                _safe_extract_zip(zf, dest)
        assert not op.exists(op.join(str(tmpdir), 'evil.txt'))


def test_safe_extract_tar(tmpdir):
    """Test Tar Slip, unsafe symlink/hardlink, and device protection."""
    dest = op.join(str(tmpdir), 'dest')
    os.makedirs(dest)

    # Valid archive with normal file and intra-destination symlink
    good_tar = op.join(str(tmpdir), 'good.tar.gz')
    with tarfile.open(good_tar, 'w:gz') as tf:
        info = tarfile.TarInfo('sub/ok.txt')
        data = b'hello'
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo('sub/link.txt')
        link.type = tarfile.SYMTYPE
        link.linkname = 'ok.txt'
        tf.addfile(link)
        nested = tarfile.TarInfo('sub/deep/rel_link.txt')
        nested.type = tarfile.SYMTYPE
        nested.linkname = '../ok.txt'
        tf.addfile(nested)
    with tarfile.open(good_tar, 'r:gz') as tf:
        _safe_extract_tar(tf, dest)
    assert op.isfile(op.join(dest, 'sub', 'ok.txt'))
    assert op.isfile(op.join(dest, 'sub', 'deep', 'rel_link.txt'))

    # Path traversal member
    bad_tar = op.join(str(tmpdir), 'traversal.tar.gz')
    with tarfile.open(bad_tar, 'w:gz') as tf:
        info = tarfile.TarInfo('../evil.txt')
        info.size = 3
        tf.addfile(info, io.BytesIO(b'bad'))
    with tarfile.open(bad_tar, 'r:gz') as tf:
        with pytest.raises(ValueError, match='Refusing to extract'):
            _safe_extract_tar(tf, dest)
    assert not op.exists(op.join(str(tmpdir), 'evil.txt'))

    # Escaping relative symlink
    sym_tar = op.join(str(tmpdir), 'sym.tar.gz')
    with tarfile.open(sym_tar, 'w:gz') as tf:
        link = tarfile.TarInfo('sub/escape')
        link.type = tarfile.SYMTYPE
        link.linkname = '../../outside'
        tf.addfile(link)
    with tarfile.open(sym_tar, 'r:gz') as tf:
        with pytest.raises(ValueError, match='symlink outside destination'):
            _safe_extract_tar(tf, dest)

    # Absolute symlink
    abs_sym_tar = op.join(str(tmpdir), 'abs_sym.tar.gz')
    with tarfile.open(abs_sym_tar, 'w:gz') as tf:
        link = tarfile.TarInfo('abs_escape')
        link.type = tarfile.SYMTYPE
        link.linkname = '/etc/passwd'
        tf.addfile(link)
    with tarfile.open(abs_sym_tar, 'r:gz') as tf:
        with pytest.raises(ValueError, match='absolute symlink'):
            _safe_extract_tar(tf, dest)

    # Chained symlink traversal (second symlink escapes via first symlink)
    chain_tar = op.join(str(tmpdir), 'chain_sym.tar.gz')
    with tarfile.open(chain_tar, 'w:gz') as tf:
        d = tarfile.TarInfo('sub2')
        d.type = tarfile.DIRTYPE
        d.mode = 0o755
        tf.addfile(d)
        l1 = tarfile.TarInfo('sub2/up')
        l1.type = tarfile.SYMTYPE
        l1.linkname = '..'
        tf.addfile(l1)
        l2 = tarfile.TarInfo('sub2/up/escape2')
        l2.type = tarfile.SYMTYPE
        l2.linkname = '..'
        tf.addfile(l2)
    with tarfile.open(chain_tar, 'r:gz') as tf:
        with pytest.raises(ValueError, match='Refusing to extract'):
            _safe_extract_tar(tf, dest)

    # Read-only directory listed before its child extracts cleanly
    ro_tar = op.join(str(tmpdir), 'ro_dir.tar.gz')
    with tarfile.open(ro_tar, 'w:gz') as tf:
        d = tarfile.TarInfo('ro_sub')
        d.type = tarfile.DIRTYPE
        d.mode = 0o555
        tf.addfile(d)
        child = tarfile.TarInfo('ro_sub/child.txt')
        child.size = 2
        tf.addfile(child, io.BytesIO(b'ok'))
    with tarfile.open(ro_tar, 'r:gz') as tf:
        _safe_extract_tar(tf, dest)
    assert op.isfile(op.join(dest, 'ro_sub', 'child.txt'))
    os.chmod(op.join(dest, 'ro_sub'), 0o755)

    # Device / FIFO member
    fifo_tar = op.join(str(tmpdir), 'fifo.tar.gz')
    with tarfile.open(fifo_tar, 'w:gz') as tf:
        dev = tarfile.TarInfo('myfifo')
        dev.type = tarfile.FIFOTYPE
        tf.addfile(dev)
    with tarfile.open(fifo_tar, 'r:gz') as tf:
        with pytest.raises(ValueError, match='device/FIFO'):
            _safe_extract_tar(tf, dest)


run_tests_if_main()
