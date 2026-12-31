"""CPU only. python3 rt40zc_selftest.py /path/to/headers (llama, ggml, mtmd, nlohmann)."""
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile
import time


def build(d):
    obj = d / 'mock.o'
    sp.run(['g++', '-std=c++17', '-Wno-deprecated-declarations',
            *['-I'+p for p in sys.argv[1:]], '-c', Path(__file__).with_name('rt40zc_mock.cpp'),
            '-o', obj], check=True)
    # Unused backends (mtmd, logits, etc.) must fail loudly if ever reached.
    names = sp.check_output(['nm', '-u', obj], text=True).split()
    traps = d / 'traps.cpp'
    traps.write_text(''.join('extern "C" void '+s+'(){__builtin_trap();}\n'
                             for s in names if s.startswith(('llama_', 'mtmd_', 'ggml_'))))
    sp.run(['g++', obj, traps, '-o', d/'mock'], check=True)


def run(d, mode):
    d.mkdir()
    os.chdir(d)
    env = dict(TZ='UTC', RT40_CLOCK=mode, RT40_PUPPET='1', HID_LAYER='26',
               RT40_CLOCK_START='2026-12-30T18:59:58-05:00', PERCEPT='1',
               PERCEPT_TIER='1', PERCEPT_FULL_S='1', STAMP_RULE='1',
               TICK_S='3600' if mode == 'wall' else '0')
    cmd = [d.parent/'mock', 'unused', '.', '200000']
    if mode == 'input':
        fail = sp.run(cmd, env={**env, 'RT40_PUPPET':'0'}, capture_output=True)
        assert fail.returncode == 1 and b'requires RT40_PUPPET=1' in fail.stderr
        print('PASS input rejects PUPPET=0 before backend init')
    inbox, feed, log, done, ctx = map(Path, ('inbox.txt','percept.txt','events.jsonl','tick_done','context'))
    Path('a').write_bytes(struct.pack('ff', 1, 2))
    Path('b').write_bytes(struct.pack('f', 3))
    vectors = 'VEC\tglance\t\tb\t1\nVEC\tsight\t\ta\t2\tb\t1\nVEC\theard\t\tb\t1\n'
    reset = '{"who":"control","op":"reset"}\n'

    def put(path, data):
        with path.open('a') as f:
            f.write(data)

    def wait(cond):
        until = time.monotonic()+8
        while not cond():
            assert p.poll() is None and time.monotonic()<until, log.read_bytes()[-400:]
            time.sleep(.001)

    def events(kind):
        return [e for e in map(json.loads, (r for r in log.read_bytes().splitlines(keepends=True) if r.endswith(b'\n')))
                if e['kind']==kind]

    def ack(n):
        wait(lambda: len(events('clock_tick')) == n)
        e = events('clock_tick')[-1]
        magic,layer,dim,_,count,t,pos,seq,_,row = struct.unpack('<4sIIIQdii24sf',Path('hidden.bin').read_bytes())
        assert (magic,layer,dim,seq)==(b'HID1',26,1,0)
        assert count==e['hid_count'] and pos==e['pos']==row==ctx.stat().st_size-1
        assert t==e['tick_s']==e['t']==float(done.read_text())
        assert len(events('hidden'))==n

    p = sp.Popen(cmd, env=env, stdout=sp.DEVNULL)
    try:
        wait(lambda: log.exists() and events('puppet_mode'))
        initial = ctx.read_bytes()
        put(feed, vectors)
        if mode=='wall':
            wait(lambda: events('inserted'))
        else:
            put(inbox, '{"who":"control","op":"puppet","on":false}\n')
            wait(lambda: events('control_rejected'))
            put(feed, 'TICK\t0.')
            time.sleep(.05)
            assert ctx.read_bytes()==initial and not done.exists() and not Path("hidden.bin").exists() and not events('tick')
            put(feed, '125\n')
            ack(1)
            assert b'[2026-12-30 23:59 +00:00 Wed]' in ctx.read_bytes()
            print('PASS no tick on speech/partial line, first TICK 0.125, HID1 L26 once')
        order = [e['vkind'] for e in events('percept_vec')]
        assert order==['sight','glance','heard']
        if mode=='input':
            put(feed, 'TICK\t1.125\nTICK\t2\n')
            ack(3)
            assert [e['t'] for e in events('percept_tier') if e['text']=='downgrade']==[1.125]
            assert b'[23:59:59]' in ctx.read_bytes() and b'[2026-12-31 00:00 +00:00 Thu]' in ctx.read_bytes()
            print('PASS two queued ticks, tier downgrade at 1.125, UTC midnight at 2')
        put(inbox, 'discard me\n'+reset)
        wait(lambda: events('reset'))
        assert ctx.read_bytes()==initial and not done.exists() and not Path("hidden.bin").exists()
        print('PASS',mode,'order',order,'reset identical',len(initial),'system bytes')
        if mode=='input':
            put(feed, 'TICK\t0\n')
            ack(4)
            assert events('clock_tick')[-1]['hid_count']==1 and b'discard me' not in ctx.read_bytes()
            assert b'[2026-12-30 23:59 +00:00 Wed]' in ctx.read_bytes()
            put(feed, 'TICK\t2\nTICK\t302\n')
            ack(6)
            assert b'[00:05]' in ctx.read_bytes()
            put(inbox, reset)
            wait(lambda: len(events('reset'))==2)
            assert ctx.read_bytes()==initial and not done.exists()
            print('PASS STAMP_RULE [00:05], second reset and TICK restart')
            start = time.monotonic()
            put(feed, ''.join(f'TICK\t{i}\n' for i in range(1,1001)))
            wait(lambda: done.exists() and done.read_text().strip()=='1000.0')
            elapsed = time.monotonic()-start
            ack(1006)
            assert [e['hid_count'] for e in events('clock_tick')[6:]]==list(range(1,1001))
            print(f'PASS 1000 simulated ticks, 1000 hidden writes, {elapsed:.3f}s')
    finally:
        Path('stop').touch()
        assert p.wait(timeout=3)==0


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    build(root)
    run(root/'wall','wall')
    run(root/'input','input')
