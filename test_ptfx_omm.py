"""Smoke test for ptfx_omm.py's HTTP endpoints (no browser needed).

Run: uv run pytest test_ptfx_omm.py
(needs ../tracker-ce/editor-fx-sdk, override: PTFX_SDK)
"""
import array
import base64
import json
import math
import os
import sys
import tempfile
import urllib.request
import wave

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))  # ptfx-omm (ptfx_omm.py lives here)
SDK = os.environ.get("PTFX_SDK") or os.path.normpath(
    os.path.join(HERE, "..", "tracker-ce", "editor-fx-sdk"))  # effects/
sys.path.insert(0, HERE)
import ptfx_omm as A  # noqa: E402

RATE = 44100
N = RATE  # 1 second


def make_sine_wav(path, channels=2):
    w = wave.open(path, "wb")
    w.setnchannels(channels)
    w.setsampwidth(2)
    w.setframerate(RATE)
    out = array.array("h")
    for i in range(N):
        v = int(0.5 * 32767 * math.sin(2 * math.pi * 440 * i / RATE))
        out.append(v)
        if channels == 2:
            out.append(v)
    w.writeframes(out.tobytes())
    w.close()
    return path


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.read()


def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http": e.code, "body": e.read().decode()[:200]}


@pytest.fixture
def wav(tmp_path):
    p = str(tmp_path / "sine.wav")
    make_sine_wav(p, 2)
    return p


@pytest.fixture
def app_factory(tmp_path):
    apps = []

    def factory(plugin, wav_path=None, length=2.0):
        path = plugin if os.path.isabs(plugin) else os.path.join(SDK, "effects", plugin)
        app = A.create_app(path, wav_path, length)
        apps.append(app)
        return app

    yield factory
    for app in apps:
        app["server"].shutdown()


def test_add_silence(app_factory, wav):
    # 1) effect plugin: serves the page + meta, extends output by the added silence
    app = app_factory("add_silence.c", wav)
    base = f"http://127.0.0.1:{app['port']}"

    status, body = get(base + "/")
    assert status == 200 and b"<canvas" in body

    meta = json.loads(get(base + "/meta")[1])
    assert meta["name"] == "Add Silence"
    assert len(meta["params"]) == 2 and meta["params"][1]["label"] == "Length"
    assert meta["input"] and meta["input"]["rate"] == RATE and meta["input"]["channels"] == 2
    assert meta["isGen"] is False

    r = post(base + "/run", {"values": [0, 2500]})
    assert r.get("produced") == N + int(2.5 * RATE)
    assert r.get("channels") == 2
    data = base64.b64decode(r.get("b64", ""))
    assert len(data) == r["produced"] * 2 * 2

    r = post(base + "/run", {"values": [0, 100]})
    assert r.get("produced") == N + int(0.1 * RATE)
    r = post(base + "/run", {"values": [1, 100]})
    assert r.get("produced") == N + int(0.1 * RATE)  # Where=End still extends


def test_analog_kick_gen(app_factory):
    # 2) generator plugin: no input, mono output of the requested length
    app = app_factory("analog_kick_gen.c", None, 1.0)
    base = f"http://127.0.0.1:{app['port']}"
    meta = json.loads(get(base + "/meta")[1])
    assert meta["isGen"] is True and meta["input"] is None

    r = post(base + "/run", {"values": [140, 45, 350, 0.7]})
    assert r.get("produced") == N
    assert r.get("channels") == 1
    a = array.array("h")
    a.frombytes(base64.b64decode(r["b64"]))
    assert max(abs(v) for v in a) > 1000


def test_upload_path(app_factory, wav):
    # 3) no --wav: upload PCM via /input, then run
    app = app_factory("add_silence.c", None)
    base = f"http://127.0.0.1:{app['port']}"
    meta = json.loads(get(base + "/meta")[1])
    assert meta["input"] is None
    r = post(base + "/run", {"values": [0, 2500]})
    err = r.get("error") or r.get("body", "")
    assert "upload" in err

    pcm = base64.b64encode(A.interleave([array.array("h", [i % 1000 for i in range(N)]),
                                         array.array("h", [i % 1000 for i in range(N)])])).decode()
    r = post(base + "/input", {"rate": RATE, "channels": 2, "pcm": pcm})
    assert r.get("channels") == 2 and r.get("samples") == N
    meta = json.loads(get(base + "/meta")[1])
    assert meta["input"] and meta["input"]["rate"] == RATE
    r = post(base + "/run", {"values": [0, 2500]})
    assert r.get("produced") == N + int(2.5 * RATE)

    # trailing-garbage WAV: JS respects the declared data chunk size; some
    # writers append stray bytes. Guard an off-by-one payload at the Python layer.
    raw = open(wav, "rb").read()
    data_off = raw.index(b"data") + 8
    data_sz = int.from_bytes(raw[data_off - 4:data_off], "little")
    pcm = raw[data_off:data_off + data_sz]  # exactly what the JS parser sends
    r = post(base + "/input", {"rate": RATE, "channels": 2, "pcm": base64.b64encode(pcm).decode()})
    assert r.get("samples") == N
    r = post(base + "/run", {"values": [0, 2500]})
    assert r.get("produced") == N + int(2.5 * RATE)
    odd = base64.b64encode(pcm[:-1]).decode()  # simulate an off-by-one payload
    r = post(base + "/input", {"rate": RATE, "channels": 2, "pcm": odd})
    assert r.get("samples") == N - 1


def test_stereo_to_mono(app_factory, wav):
    # 4) 2ch input -> 1ch output
    app = app_factory("stereo_to_mono.c", wav)
    base = f"http://127.0.0.1:{app['port']}"
    r = post(base + "/run", {"values": [0, 0]})
    assert r.get("channels") == 1 and r.get("produced") == N


def test_mono_stereo_delay_remains_mono(app_factory, tmp_path):
    # Mono input is duplicated for processing, but identical output stays mono.
    mono_wav = str(tmp_path / "mono.wav")
    make_sine_wav(mono_wav, 1)
    with wave.open(mono_wav, "rb") as w:
        mono = array.array("h")
        mono.frombytes(w.readframes(w.getnframes()))

    app = app_factory("stereo_delay.c", mono_wav)
    base = f"http://127.0.0.1:{app['port']}"
    meta = json.loads(get(base + "/meta")[1])
    assert meta["input"]["channels"] == 1

    r = post(base + "/run", {"values": [40, 0, 100, 1]})  # 40 ms, Fdbk=0, Mix=100, Cut Off
    assert r.get("channels") == 1
    d = int(40 * RATE / 1000)
    assert r.get("produced") == N  # no tail (Cut Off)
    a = array.array("h")
    a.frombytes(base64.b64decode(r["b64"]))
    assert all(v == 0 for v in a[:d])
    assert a[d:d + 5000] == mono[:5000]


def test_mono_transient_shaper_remains_mono(app_factory, tmp_path):
    mono_wav = str(tmp_path / "mono.wav")
    make_sine_wav(mono_wav, 1)
    app = app_factory("transient_shaper.c", mono_wav)
    base = f"http://127.0.0.1:{app['port']}"

    for values in ([0, 0], [9, -6]):
        r = post(base + "/run", {"values": values})
        assert r.get("channels") == 1
        assert r.get("produced") == N
        assert len(base64.b64decode(r["b64"])) == N * 2


def test_mono_haas_can_create_stereo(app_factory, tmp_path):
    mono_wav = str(tmp_path / "mono.wav")
    make_sine_wav(mono_wav, 1)
    app = app_factory("haas.c", mono_wav)
    base = f"http://127.0.0.1:{app['port']}"
    r = post(base + "/run", {"values": [10, 0]})
    assert r.get("channels") == 2
    samples = array.array("h")
    samples.frombytes(base64.b64decode(r["b64"]))
    assert samples[0::2] != samples[1::2]


def test_existing_stereo_remains_stereo(app_factory, wav):
    app = app_factory("transient_shaper.c", wav)
    base = f"http://127.0.0.1:{app['port']}"
    r = post(base + "/run", {"values": [9, -6]})
    assert r.get("channels") == 2
    assert len(base64.b64decode(r["b64"])) == N * 4


FILE_PARAM_PLUGIN = r'''
// PTFX_NAME: File Test
// PTFX_AUTHOR: ptfx-omm
// PTFX_FLAGS: EFFECT
// PTFX_SCRATCH: 0

#include "tracker_plugin.h"

const PluginParam PLUGIN_PARAMS[3] = {
    PTFX_PARAM_FILE("Src", ".wav"),
    PTFX_PARAM_FLOAT("Gain", 0.0f, 1.0f, 1.0f, 0.01f, ""),
    PTFX_PARAM_SAVE_FILE("Export", ".dat")
};

static const PtfxHostApi* s_host = 0;
static const int16_t* s_sec = 0;
static uint32_t s_frames = 0;
static uint8_t s_ch = 0;
static float s_gain = 1.0f;
static uint32_t s_pos = 0;  // absolute frame cursor: process_block gets chunks

void plugin_init(void* scratch_mem, uint32_t scratch_size, const PtfxHostApi* host) {
    (void)scratch_mem; (void)scratch_size;
    s_host = host;
    s_pos = 0;
    s_sec = (host && host->get_secondary_sample)
          ? host->get_secondary_sample(&s_frames, &s_ch) : 0;
}

void plugin_set_param(uint8_t index, float value) {
    if (index == 1) s_gain = value;
    if (index == 2 && value > 0.5f && s_host && s_sec &&
        s_host->get_selected_file_path && s_host->read_file && s_host->write_file) {
        const char* src = s_host->get_selected_file_path(0);
        const char* dst = s_host->get_selected_file_path(2);
        uint8_t blob[4 + 4 * sizeof(int16_t)];
        s_host->memset(blob, 0, sizeof(blob));
        if (src[0]) s_host->read_file(src, blob, 4);
        s_host->memcpy(blob + 4, s_sec, 4 * sizeof(int16_t));
        s_host->write_file(dst, blob, sizeof(blob));
    }
}

int32_t plugin_process_block(const int16_t** in, int16_t** out, uint32_t samples, uint8_t channels) {
    (void)in; (void)channels;
    if (!out || !out[0]) return 0;
    for (uint32_t i = 0; i < samples; i++) {
        int32_t v = (s_sec && s_frames) ? s_sec[((s_pos + i) % s_frames) * s_ch] : 0;
        out[0][i] = SATURATE_16BIT((int32_t)(v * s_gain));
    }
    s_pos += samples;
    return (int32_t)samples;
}
'''


def test_file_and_save_params(app_factory, tmp_path):
    # 5) PARAM_FILE / PARAM_SAVE_FILE: picked file -> secondary sample + path,
    #    save param -> write_file() into the app out dir, downloadable.
    src = tmp_path / "file_param.c"
    src.write_text(FILE_PARAM_PLUGIN)
    mono_wav = str(tmp_path / "mono.wav")
    make_sine_wav(mono_wav, 1)
    pcm = open(mono_wav, "rb").read()
    pcm = pcm[pcm.index(b"data") + 8:]

    app = app_factory(str(src), mono_wav)
    base = f"http://127.0.0.1:{app['port']}"
    meta = json.loads(get(base + "/meta")[1])
    assert [p["type"] for p in meta["params"]] == ["w", "f", "s"]
    assert meta["params"][0]["unit"] == ".wav" and meta["params"][2]["unit"] == ".dat"

    r = post(base + "/run", {"values": [0, 1, 0]})
    assert r.get("produced") == N and base64.b64decode(r["b64"]) == b"\0" * (N * 2)
    assert r.get("written") == []

    r = post(base + "/file", {"index": 0, "name": "mono.wav",
                              "b64": base64.b64encode(open(mono_wav, "rb").read()).decode()})
    assert r.get("ok") and r.get("frames") == N and r.get("channels") == 1

    r = post(base + "/run", {"values": [0, 1, 0], "saves": {"2": "dump"}})
    assert base64.b64decode(r["b64"]) == pcm
    assert r.get("written") == [{"name": "dump.dat", "size": 12}]
    assert get(base + "/download?name=dump.dat")[1] == b"RIFF" + pcm[:8]
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/download?name=../sec.pcm")  # only out/ files are served
    assert e.value.code == 404
