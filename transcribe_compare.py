#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用本机已安装的 faster-whisper 转写视频音频：先按指定语言(默认泰语 th)跑一次，
再用自动语言检测跑一次，输出带时间戳的逐句文字、两次结果对比，
并标出疑似"不是人说话"的片段(歌曲/电子音/重复短语)及依据。

约束(脚本本身保证)：
  * 只读视频：用 faster-whisper 自带的 PyAV 在内存里解码音频，不写临时文件，
    不调用 ffmpeg，不修改/移动/重命名视频。
  * 不联网：设置 HF_HUB_OFFLINE=1，并以 local_files_only=True 加载模型；
    模型不在本地时直接报错，不会去下载。
  * 不上传：脚本没有任何网络代码，唯一输出是本地文本文件。

用法：
  python transcribe_compare.py 视频文件 --model 模型名或本地模型目录 [--out 结果.txt]
  例：python transcribe_compare.py D:\\videos\\a.mp4 --model D:\\models\\faster-whisper-large-v3
      python transcribe_compare.py a.mp4 --model large-v3        # 模型已在本机 HF 缓存里
  python transcribe_compare.py --selftest                         # 只自检分析逻辑，不需要视频/模型
"""
import argparse
import difflib
import os
import re
import sys
from collections import Counter

# 必须在导入 faster_whisper / huggingface_hub 之前设置，强制离线
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

SR = 16000
MUSIC_MARKERS = ("♪", "♫", "♬", "[music]", "(music)", "[เพลง]", "[ดนตรี]", "เพลง", "ดนตรี",
                 "music", "singing", "[applause]", "ขอบคุณที่รับชม", "ติดตามช่อง", "subscribe",
                 "字幕", "请不吝点赞")


# ----------------------------------------------------------------- 工具函数
def ts(t):
    t = max(0.0, float(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return "%02d:%02d:%06.3f" % (h, m, s)


def clean(text):
    """去掉空白和标点，只保留字母/数字/泰文等，用来比较与查重。"""
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE).lower()


def repeat_cover(text):
    """文本中被"短单元连续重复>=3次"覆盖的比例(0~1)，如 'ลาลาลาลา'、'啦啦啦啦'。"""
    c = clean(text)
    if len(c) < 6:
        return 0.0
    best = 0
    for m in re.finditer(r"(.{1,12}?)\1{2,}", c):
        best = max(best, len(m.group(0)))
    return best / len(c)


def audio_features(samples, start, end):
    """返回 (rms_dbfs, tonal_ratio)。tonal_ratio 高(>0.6)表示能量集中在单一频率上，
    像持续的电子音/哔声；人声和普通音乐通常低得多。"""
    import numpy as np
    a = int(max(0, start) * SR)
    b = int(min(len(samples) / SR, end) * SR)
    seg = samples[a:b]
    if len(seg) < 2048:
        return None, None
    rms = float(np.sqrt(np.mean(seg.astype("float64") ** 2)) + 1e-12)
    rms_db = 20 * np.log10(rms)
    win = np.hanning(2048)
    ratios = []
    for i in range(0, len(seg) - 2048, 1024):
        spec = np.abs(np.fft.rfft(seg[i:i + 2048] * win)) ** 2
        tot = spec.sum()
        if tot <= 1e-9:
            continue
        k = int(spec.argmax())
        ratios.append(spec[max(0, k - 2):k + 3].sum() / tot)
    return rms_db, (float(np.mean(ratios)) if ratios else None)


def judge(seg, samples, repeat_counts):
    """对一个 segment 做规则判断。返回 (level, reasons)；
    level: 'NONHUMAN'(疑似非人声) / 'CHECK'(可疑，需人工听) / ''(正常)。"""
    strong, weak = [], []
    text = seg["text"].strip()
    dur = max(1e-6, seg["end"] - seg["start"])
    c = clean(text)

    nsp, lp, cr = seg.get("no_speech_prob"), seg.get("avg_logprob"), seg.get("compression_ratio")
    if nsp is not None and nsp > 0.6 and lp is not None and lp < -1.0:
        strong.append("no_speech_prob=%.2f>0.6 且 avg_logprob=%.2f<-1.0：模型自己判断这段多半没有人声(Whisper 官方的静音判据)" % (nsp, lp))
    elif nsp is not None and nsp > 0.6:
        weak.append("no_speech_prob=%.2f>0.6：模型认为可能无人声" % nsp)
    if cr is not None and cr > 2.4:
        strong.append("compression_ratio=%.2f>2.4：文本高度重复(典型的 Whisper 对音乐/噪声的循环幻觉)" % cr)
    if lp is not None and lp < -1.2:
        weak.append("avg_logprob=%.2f<-1.2：识别置信度很低(歌声/噪声/背景乐/外语时常见)" % lp)
    low = text.lower()
    hit = [m for m in MUSIC_MARKERS if m.lower() in low]
    if hit:
        strong.append("文本含音乐/套话标记 %s：Whisper 遇到音乐常输出此类内容" % "、".join(hit))
    rc = repeat_cover(text)
    if rc >= 0.6:
        strong.append("文本 %.0f%% 由短单元连续重复构成(如 'ลา ลา ลา')：像哼唱/拟声/循环幻觉" % (rc * 100))
    if c and repeat_counts.get(c, 0) >= 3 and len(c) <= 40:
        strong.append("同一短语整段视频中出现 %d 次：重复短语(片头片尾曲/循环音效/幻觉)" % repeat_counts[c])
    if c and dur > 4 and len(c) / dur < 1.0:
        weak.append("%.1f 秒只有 %d 个字符(%.2f 字符/秒)：拖长音或唱腔/背景乐可能性" % (dur, len(c), len(c) / dur))
    if c and len(c) / dur > 25:
        weak.append("%.1f 字符/秒，语速不合常理：多为幻觉文本" % (len(c) / dur))

    rms_db, tonal = audio_features(samples, seg["start"], seg["end"])
    seg["rms_db"], seg["tonal"] = rms_db, tonal
    if tonal is not None and tonal > 0.6:
        strong.append("频谱单峰占比 %.2f>0.6：能量集中在单一频率，像电子音/哔声而非人声" % tonal)

    if strong:
        return "NONHUMAN", strong + weak
    if len(weak) >= 2:
        return "NONHUMAN", weak
    if weak:
        return "CHECK", weak
    return "", []


def find_gaps(segs, total, samples, min_gap=3.0):
    """没有任何转写文字的长空档：可能是静音、纯音乐或电子音，附声学特征。"""
    out, cur = [], 0.0
    for s in sorted(segs, key=lambda x: x["start"]):
        if s["start"] - cur >= min_gap:
            out.append((cur, s["start"]))
        cur = max(cur, s["end"])
    if total - cur >= min_gap:
        out.append((cur, total))
    res = []
    for a, b in out:
        rms_db, tonal = audio_features(samples, a, b)
        if rms_db is None:
            note = "太短，无法分析"
        elif rms_db < -55:
            note = "几乎静音(%.0f dBFS)" % rms_db
        elif tonal is not None and tonal > 0.6:
            note = "有声但无文字，频谱单峰 %.2f：疑似电子音/哔声" % tonal
        else:
            note = "有声(%.0f dBFS)但模型没转出任何文字，单峰度 %.2f：疑似纯音乐/环境声/非语音" % (rms_db, tonal or 0)
        res.append((a, b, note))
    return res


# ----------------------------------------------------------------- 转写
def run_pass(model, samples, language, extra):
    segs_iter, info = model.transcribe(
        samples, language=language, beam_size=5, vad_filter=False,
        condition_on_previous_text=extra.get("cond", True), word_timestamps=False)
    segs = []
    for s in segs_iter:
        segs.append(dict(start=s.start, end=s.end, text=s.text,
                         avg_logprob=s.avg_logprob, no_speech_prob=s.no_speech_prob,
                         compression_ratio=s.compression_ratio))
    return segs, info


def analyse(segs, samples):
    counts = Counter(clean(s["text"]) for s in segs if clean(s["text"]))
    for s in segs:
        s["level"], s["reasons"] = judge(s, samples, counts)
    return segs


def render_run(title, segs, info, total, samples):
    L = ["=" * 78, title, "=" * 78]
    L.append("检测/使用语言: %s (概率 %.3f)" % (info.language, info.language_probability))
    nonh = [s for s in segs if s["level"] == "NONHUMAN"]
    chk = [s for s in segs if s["level"] == "CHECK"]
    L.append("句数: %d；疑似非人声: %d；可疑待人工听: %d" % (len(segs), len(nonh), len(chk)))
    L.append("")
    L.append("--- 逐句(时间戳 | [标记] 文字)；标记 ★=疑似非人声 ?=可疑 ---")
    for s in segs:
        mark = {"NONHUMAN": "★", "CHECK": "?", "": " "}[s["level"]]
        L.append("[%s --> %s] %s %s" % (ts(s["start"]), ts(s["end"]), mark, s["text"].strip()))
    L.append("")
    L.append("--- 疑似非人声/可疑片段及依据 ---")
    if not (nonh or chk):
        L.append("(无)")
    for s in nonh + chk:
        tag = "疑似非人声" if s["level"] == "NONHUMAN" else "可疑"
        L.append("[%s --> %s] %s：%s" % (ts(s["start"]), ts(s["end"]), tag, s["text"].strip()))
        for r in s["reasons"]:
            L.append("    · " + r)
        extra = []
        if s.get("rms_db") is not None:
            extra.append("响度 %.0f dBFS" % s["rms_db"])
        if s.get("tonal") is not None:
            extra.append("单峰度 %.2f" % s["tonal"])
        if extra:
            L.append("    · 声学: " + "，".join(extra))
    gaps = find_gaps(segs, total, samples)
    L.append("")
    L.append("--- 无转写文字的长空档(>=3秒) ---")
    if not gaps:
        L.append("(无)")
    for a, b, note in gaps:
        L.append("[%s --> %s] %s" % (ts(a), ts(b), note))
    L.append("")
    return L


def render_compare(A, B, infoA, infoB):
    L = ["=" * 78, "对比：指定语言 vs 自动检测", "=" * 78]
    L.append("指定语言轮: 句数 %d，字符数 %d" % (len(A), sum(len(clean(s["text"])) for s in A)))
    L.append("自动检测轮: 句数 %d，字符数 %d，检测为 %s (概率 %.3f)" % (
        len(B), sum(len(clean(s["text"])) for s in B), infoB.language, infoB.language_probability))
    thai = sum(1 for ch in "".join(s["text"] for s in B) if "\u0e00" <= ch <= "\u0e7f")
    allc = len(clean("".join(s["text"] for s in B))) or 1
    L.append("自动检测轮中泰文字符占比: %.0f%%" % (100.0 * thai / allc))
    L.append("注：自动语言检测只看音频开头约 30 秒；若开头是音乐/片头，检测结果可能不可靠。")
    L.append("")
    L.append("--- 按时间重叠配对(相似度 1.00=完全相同) ---")
    used = set()
    for a in A:
        best, bi, bov = None, None, 0.0
        for i, b in enumerate(B):
            ov = min(a["end"], b["end"]) - max(a["start"], b["start"])
            if ov > bov:
                best, bi, bov = b, i, ov
        if best is None or bov < 0.3 * (a["end"] - a["start"]):
            L.append("[%s] 仅指定语言轮有：%s" % (ts(a["start"]), a["text"].strip()))
            continue
        used.add(bi)
        sim = difflib.SequenceMatcher(None, clean(a["text"]), clean(best["text"])).ratio()
        if sim >= 0.999:
            L.append("[%s] 相同 (%.2f)：%s" % (ts(a["start"]), sim, a["text"].strip()))
        else:
            L.append("[%s] 不同 (%.2f)\n    指定: %s\n    自动: %s" % (
                ts(a["start"]), sim, a["text"].strip(), best["text"].strip()))
    for i, b in enumerate(B):
        if i not in used:
            ov_any = any(min(a["end"], b["end"]) - max(a["start"], b["start"]) > 0.3 * (b["end"] - b["start"]) for a in A)
            if not ov_any:
                L.append("[%s] 仅自动检测轮有：%s" % (ts(b["start"]), b["text"].strip()))
    L.append("")
    return L


# ----------------------------------------------------------------- 自检
def selftest():
    import numpy as np
    t = np.arange(SR * 6) / SR
    tone = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype("float32")
    rng = np.random.default_rng(0)
    noise = (0.05 * rng.standard_normal(SR * 6)).astype("float32")
    samples = np.concatenate([tone, noise])

    def mk(s, e, text, lp=-0.3, nsp=0.05, cr=1.2):
        return dict(start=s, end=e, text=text, avg_logprob=lp, no_speech_prob=nsp, compression_ratio=cr)
    segs = [
        mk(0, 6, "ปี๊บ"),                                       # 纯音 -> 单峰
        mk(6, 9, "สวัสดีครับ วันนี้อากาศดีมาก"),                  # 正常
        mk(9, 11, "ลา ลา ลา ลา ลา ลา", cr=2.9),                  # 重复
        mk(11, 12, "ขอบคุณที่รับชม"), mk(12, 12.9, "ขอบคุณที่รับชม"), mk(10, 11, "ขอบคุณที่รับชม"),
        mk(9, 10, "ก", lp=-1.4, nsp=0.8),                        # 无声
    ]
    analyse(segs, samples)
    got = [s["level"] for s in segs]
    print("levels:", got)
    assert got[0] == "NONHUMAN", "纯音应被标记"
    assert got[1] == "", "正常句不应被标记"
    assert got[2] == "NONHUMAN" and got[3] == "NONHUMAN" and got[6] == "NONHUMAN"
    gaps = find_gaps([mk(6, 7, "x")], 12, samples, 3.0)
    print("gaps:", gaps)
    assert len(gaps) == 2 and "电子音" in gaps[0][2], "纯音空档应被识别为电子音"
    print("selftest OK")


# ----------------------------------------------------------------- 主程序
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="视频(或音频)文件路径，只读")
    ap.add_argument("--model", help="faster-whisper 模型名(须已在本机缓存)或本地模型目录")
    ap.add_argument("--lang", default="th", help="第一轮指定的语言，默认 th(泰语)")
    ap.add_argument("--out", default="transcript_result.txt", help="结果文本文件，默认 ./transcript_result.txt")
    ap.add_argument("--device", default="auto", help="auto/cpu/cuda")
    ap.add_argument("--compute-type", default="default", help="如 int8 / float16 / int8_float16，默认 default")
    ap.add_argument("--no-cond", action="store_true", help="关闭 condition_on_previous_text(可减少重复循环)")
    ap.add_argument("--selftest", action="store_true", help="只自检分析逻辑，不需要视频和模型")
    args = ap.parse_args()

    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if args.selftest:
        return selftest()
    if not args.video or not args.model:
        ap.error("需要提供 视频路径 和 --model")
    if not os.path.isfile(args.video):
        sys.exit("找不到视频文件: " + args.video)
    out_abs, vid_abs = os.path.abspath(args.out), os.path.abspath(args.video)
    if out_abs == vid_abs:
        sys.exit("--out 不能指向视频文件本身")

    import faster_whisper
    from faster_whisper import WhisperModel, decode_audio

    print("读取并解码音频(只读，内存中处理)...")
    samples = decode_audio(args.video, sampling_rate=SR)
    total = len(samples) / SR
    print("音频时长 %s" % ts(total))

    print("加载模型(仅本地，不联网)...")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type,
                         local_files_only=True)
    extra = {"cond": not args.no_cond}

    print("第 1 轮：指定语言 %s ..." % args.lang)
    A, infoA = run_pass(model, samples, args.lang, extra)
    analyse(A, samples)
    print("第 2 轮：自动检测语言 ...")
    B, infoB = run_pass(model, samples, None, extra)
    analyse(B, samples)

    L = ["faster-whisper 转写结果(只读处理，未修改视频，未联网)",
         "视频: %s" % vid_abs,
         "音频时长: %s" % ts(total),
         "模型: %s  device=%s  compute_type=%s  faster-whisper=%s" % (
             args.model, args.device, args.compute_type, getattr(faster_whisper, "__version__", "?")),
         "说明：★/疑似非人声 是基于 Whisper 置信度、重复度、声学单峰度的规则判断，只是线索，"
         "不是定论，建议对标记时间点人工听一遍。", ""]
    L += render_run("第 1 轮：指定语言 = %s" % args.lang, A, infoA, total, samples)
    L += render_run("第 2 轮：自动检测语言", B, infoB, total, samples)
    L += render_compare(A, B, infoA, infoB)

    with open(out_abs, "w", encoding="utf-8-sig") as f:   # utf-8-sig：Windows 记事本也能正确显示泰文
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\n已写入: " + out_abs)


if __name__ == "__main__":
    main()
