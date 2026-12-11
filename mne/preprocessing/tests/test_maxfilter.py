# License: BSD (3-clause)

import os.path as op
import subprocess

import pytest

from mne.preprocessing import apply_maxfilter


def test_apply_maxfilter_no_shell_injection(tmpdir, monkeypatch):
    """Test that apply_maxfilter invokes subprocess.call with argv list."""
    calls = []

    def _fake_call(cmd, *args, **kwargs):
        calls.append((cmd, kwargs))
        return 0

    monkeypatch.setattr(subprocess, 'call', _fake_call)
    monkeypatch.delenv('_MNE_MAXFILTER_TEST', raising=False)

    sentinel = op.join(str(tmpdir), 'injected')
    evil_in = op.join(str(tmpdir), 'raw; touch %s #.fif' % sentinel)
    evil_out = op.join(str(tmpdir), 'out $(touch %s).fif' % sentinel)

    origin = apply_maxfilter(
        evil_in, evil_out, origin=[0., 0., 40.], frame='head',
        bad=['MEG0111', '0121'], skip=[(0.0, 10.0)], force=True,
        st=True, st_buflen=16.0, st_corr=0.96, mv_comp='inter',
        mv_headpos=True, mv_hp=op.join(str(tmpdir), 'hp file.txt'),
        linefreq=60, mx_args='-v -nosss', overwrite=False)

    assert origin == '0.0 0.0 40.0'
    assert not op.exists(sentinel)
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert isinstance(cmd, list)
    assert not kwargs.get('shell', False)
    assert cmd[0] == 'maxfilter'
    assert cmd[cmd.index('-f') + 1] == evil_in
    assert cmd[cmd.index('-o') + 1] == evil_out
    assert '-bad' in cmd
    assert '0111' in cmd
    assert '0121' in cmd
    assert '-v' in cmd
    assert '-nosss' in cmd

    # Non-zero exit code still raises RuntimeError
    monkeypatch.setattr(subprocess, 'call', lambda cmd, *a, **kw: 2)
    with pytest.raises(RuntimeError, match='non-zero exit status 2'):
        apply_maxfilter(evil_in, evil_out, origin=[0., 0., 40.],
                        overwrite=False)

    # _MNE_MAXFILTER_TEST=true mode still skips execution and succeeds
    monkeypatch.setenv('_MNE_MAXFILTER_TEST', 'true')
    assert apply_maxfilter(evil_in, evil_out, origin=[0., 0., 40.],
                           overwrite=False) == '0.0 0.0 40.0'
    assert not op.exists(sentinel)


def test_apply_maxfilter_bad_channel_parsing(tmpdir, monkeypatch):
    """Test bad channel parsing with spaces in 'MEG 0111' names."""
    calls = []
    monkeypatch.setattr(subprocess, 'call',
                        lambda cmd, *a, **kw: calls.append(cmd) or 0)
    monkeypatch.delenv('_MNE_MAXFILTER_TEST', raising=False)

    in_f = op.join(str(tmpdir), 'in.fif')
    out_f = op.join(str(tmpdir), 'out.fif')

    apply_maxfilter(in_f, out_f, origin=[0., 0., 40.],
                    bad='MEG 0111 MEG 0121', overwrite=False)
    apply_maxfilter(in_f, out_f, origin=[0., 0., 40.],
                    bad=['MEG 0111', 'MEG0121', '0131'], overwrite=False)

    for cmd, expected in zip(calls, (['0111', '0121'],
                                     ['0111', '0121', '0131'])):
        idx = cmd.index('-bad')
        auto_idx = cmd.index('-autobad')
        assert cmd[idx + 1:auto_idx] == expected
