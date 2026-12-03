"""Self-contained HTML review; all pictures and data stay local."""
from bisect import bisect_left, bisect_right
from html import escape
import json
from pathlib import Path


SOURCE_LABELS = {"burned_in_easyocr": "画面硬字幕", "burned_in_edge_roi_easyocr": "画面硬字幕",
                 "embedded_subtitle": "文件字幕轨", "bilibili_subtitle": "B 站字幕",
                 "faster_whisper": "语音补齐", "qwen3_asr": "Qwen3-ASR 语音补齐",
                 "mixed": "按时间段选择来源"}
LANGUAGE_LABELS = {"zh": "中文", "en": "英语", "ja": "日语", "ko": "韩语"}


def format_time(ms):
    seconds, milliseconds = divmod(round(ms), 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def _cue_label(row):
    codes = [line["language"] for line in row.get("language_lines", []) if line.get("language")]
    if not codes and row.get("language"):
        codes = [row["language"]]
    label = " / ".join(LANGUAGE_LABELS.get(code, code) for code in dict.fromkeys(codes))
    return f'<span class="source">{escape(label)}</span> ' if label else ""


def _timed_cues(rows):
    return "".join('<li>' + format_time(row["start_ms"]) + '–' + format_time(row["end_ms"])
                   + ' ' + _cue_label(row) + _cue_text(row) + '</li>' for row in rows)


def _cue_text(row):
    text = escape(row["text"]).replace("\n", "<br>")
    if row.get("needs_review"):
        text += ' <strong class="source">需回听</strong>'
    if "raw_text" in row:
        text += ('<details><summary>原始识别</summary>' +
                 escape(row["raw_text"]).replace("\n", "<br>") + '</details>')
    return text


def _speech_review_summary(review):
    if not review:
        return ""
    failed = "、".join(f"{format_time(start)}–{format_time(end)}"
                     for start, end in review["failed_ranges_ms"])
    status = (f'<p>按上下文修订 {review["changed"]}/{review["total"]} 条语音文本。'
              f'标记 {review["needs_review"]} 条需回听。修订处可展开查看原始识别。</p>')
    if failed:
        status += f'<p>以下区间校对未完成，显示原始识别：{failed}</p>'
    return status


def _delivery_summary(data):
    expected, received = data.get("expected", {}), data.get("received", {})
    missing = data.get("missing", [])
    labels = {"frame": "画面", "frames": "画面", "audio": "音频", "timeline": "观看时间",
              "subtitle": "平台字幕", "subtitles": "平台字幕", "track": "平台字幕"}
    counts = "、".join(f'{labels.get(key, key)} {received.get(key, 0)}/{total}' for key, total in expected.items())
    rows = []
    for item in missing:
        kind = labels.get(item.get("kind"), item.get("kind") or "素材")
        start, end = item.get("start_ms"), item.get("end_ms")
        span = format_time(start) if isinstance(start, (int, float)) else "时间未记下"
        if isinstance(end, (int, float)) and end != start:
            span += "–" + format_time(end)
        reason = f'（{item["reason"]}）' if item.get("reason") else ''
        rows.append(f'<li>{escape(kind)} · {escape(span)}{escape(reason)}</li>')
    if not rows and not counts:
        return ""
    detail = f'<p>已收到 / 待接收数量：{escape(counts)}</p>' if counts else ''
    if rows:
        detail += '<p>以下素材未收到，附近的记录可能不完整。</p><ul>' + ''.join(rows) + '</ul>'
    return '<section><h2>观看采集核对</h2>' + detail + '</section>'


def _board_content_html(data):
    if not data:
        return ""
    ink = escape(data["ink_image"])
    pictures = (f'<figure><a href="{ink}"><img loading="lazy" src="{ink}" '
                'alt="白底笔迹图"></a><figcaption>白底笔迹图</figcaption></figure>')
    if data.get("recovered_image"):
        recovered = escape(data["recovered_image"])
        pictures = (f'<figure><a href="{recovered}"><img loading="lazy" src="{recovered}" '
                    'alt="跨帧补齐图"></a><figcaption>跨帧补齐，灰色表示缺少画面证据</figcaption></figure>'
                    + pictures)
    stats = ""
    if "base_visible_fraction" in data:
        donors = "、".join(format_time(row["time_ms"]) for row in data.get("donors", []))
        stats = (f'<p class="muted">板面估计可见 {data["base_visible_fraction"]:.1%}，'
                 f'从原片其他时刻补入 {data["recovered_fraction"]:.1%}，'
                 f'灰色区域 {data["unresolved_fraction"]:.1%}。'
                 + (f'补图来源 {donors}。' if donors else "") + '</p>')
    evidence = ""
    if data.get("evidence_image"):
        path = escape(data["evidence_image"])
        evidence = f'<p><a href="{path}">查看补图位置</a> · 绿色为补入的画面，灰色为缺少原片证据。</p>'
    if data.get("reference_frames"):
        evidence += '<ul>' + "".join(
            f'<li><a href="{escape(row["image"])}">{format_time(row["time_ms"])}</a> · '
            f'{"该帧参与补图" if row["used_for_recovery"] else "可回查的书写过程"}</li>'
            for row in data["reference_frames"]) + '</ul>'
    formulas = ""
    if data.get("formulas"):
        formulas = '<h3>公式候选</h3>' + "".join(
            f'<figure><img loading="lazy" src="{escape(row["image"])}" alt="公式区域">'
            f'<figcaption>待核对 · <code>{escape(row["latex"])}</code></figcaption></figure>'
            for row in data["formulas"])
    elif data.get("formula_status") in {"failed", "unavailable"}:
        formulas = '<p class="muted">本地公式模型不可用，可查阅白底笔迹图。</p>'
    else:
        formulas = '<p class="muted">该区域没有输出可供核对的公式候选。</p>'
    return ('<details><summary>板书笔迹、补图与公式</summary>'
            f'{stats}{evidence}<div class="pair">{pictures}</div>{formulas}</details>')


def write_report(output, result):
    events, subtitles = result["events"], result["subtitles"]
    cards = []
    for event in events:
        metrics = event["metrics"]
        if "frame" in event:
            frame = event["frame"]
            lower, upper = event.get("explanation_range_ms",
                                     [frame["time_ms"] - 1500, frame["time_ms"] + 2500])
            nearby = [row["text"] for row in subtitles
                      if row["end_ms"] > lower and row["start_ms"] < upper]
            kind = {"classroom_board": "板书", "classroom_projection": "投影",
                    "classroom_slide": "课件", "content": "内容"}.get(event["kind"], "画面")
            board = ""
            if event.get("board_image"):
                board = (f'<figure><img loading="lazy" src="{escape(event["board_image"])}" '
                         'alt="教学区域裁切"><figcaption>教学区域</figcaption></figure>')
            material = _board_content_html(event.get("board_content"))
            cards.append(f'''<article class="event" data-score="{metrics['score']:.4f}">
            <div class="event-title"><b>{event['id']} · {format_time(frame['time_ms'])}</b><span>{kind}</span></div>
            <div class="{'pair' if board else ''}"><figure><img loading="lazy" src="{escape(frame['image'])}"
            alt="保留画面"><figcaption>该组代表帧</figcaption></figure>{board}</div>{material}
            <p class="muted">讲解时间 {format_time(max(0, lower))}–{format_time(upper)}</p>
            <p>{escape(' / '.join(nearby)) or '该时间附近没有已提取字幕'}</p></article>''')
            continue
        nearby = [row["text"] for row in subtitles
                  if row["end_ms"] > event["before"]["time_ms"] - 1500
                  and row["start_ms"] < event["after"]["time_ms"] + 1500]
        pictures = "".join(f'<figure><img loading="lazy" src="{escape(event[label]["image"])}">'
                           f'<figcaption>{name} · {format_time(event[label]["time_ms"])}</figcaption></figure>'
                           for label, name in [("before", "变化前"), ("after", "变化后")])
        cards.append(f'''<article class="event" data-score="{metrics['score']:.4f}">
          <div class="event-title"><b>{event['id']} · {format_time(event['trigger_ms'])}</b>
          <span>分数 {metrics['score']:.2f} · {escape(', '.join(metrics['signals']))}</span></div>
          <div class="pair">{pictures}</div>
          <p>{escape(' / '.join(nearby)) or '该时间附近没有已提取字幕'}</p>
          <details><summary>查看边缘与差分图</summary><div class="debug">
          <img loading="lazy" src="debug/{event['id']}_before_edges.png">
          <img loading="lazy" src="debug/{event['id']}_after_edges.png">
          <img loading="lazy" src="debug/{event['id']}_difference.png"></div>
          <pre>{escape(json.dumps(metrics, ensure_ascii=False, indent=2))}</pre>
          <p>截图选择：{escape(event['selection'])}。时间区间是采样估计，连续运动时选窗口内运动较小的一帧。</p></details></article>''')
    modern = result.get("schema_version", 1) >= 2
    dual_tracks = result.get("schema_version", 1) >= 3
    speech = sorted(result.get("speech_transcript", []), key=lambda row: row["start_ms"])
    speech_starts = [row["start_ms"] for row in speech]
    speech_ends = []
    for row in speech:
        speech_ends.append(max(row["end_ms"], speech_ends[-1] if speech_ends else 0))

    def confidence_label(row):
        confidence = row.get("confidence")
        return f"{confidence:.2f}" if isinstance(confidence, (int, float)) else "—"
    def crop_link(row):
        return f' <a href="{escape(row["image"])}" target="_blank" rel="noopener">字幕裁图</a>' if row.get("image") else ""

    def comparison(row):
        if row.get("source") in {"faster_whisper", "qwen3_asr"}:
            return '<span class="muted">已用转写补齐主列</span>'
        start, end = row["start_ms"], row["end_ms"]
        first = bisect_right(speech_ends, start)
        last = bisect_left(speech_starts, end)
        available = [item for item in speech[first:last] if item["end_ms"] > start]
        codes = {line["language"] for line in row.get("language_lines", []) if line.get("language")}
        if row.get("language"):
            codes.add(row["language"])
        matching = [item for item in available if item.get("language") in codes]
        other = [item for item in available if item not in matching]
        result = '<ul>' + _timed_cues(matching) + '</ul>' if matching else ''
        if other:
            result += ('<details><summary>原声转写 · 语言不同或未识别</summary><ul>' +
                       _timed_cues(other) + '</ul></details>')
        return result or '—'

    subtitles_header = ('<th>媒体时间</th><th>主字幕</th><th>同语言语音对照</th>' if dual_tracks else
                        '<th>媒体时间</th><th>识别文本</th><th>置信度</th>')
    subtitle_rows = []
    for row in subtitles:
        timing = f'{format_time(row["start_ms"])}–{format_time(row["end_ms"])}'
        transcript = _cue_text(row) + crop_link(row)
        if dual_tracks:
            source_label = escape(SOURCE_LABELS.get(row.get("source"), row.get("source") or "未知来源"))
            transcript += f'<div class="muted"><span class="source">{source_label}</span> {_cue_label(row)}</div>'
        related = comparison(row) if dual_tracks else confidence_label(row)
        subtitle_rows.append(f'<tr><td>{timing}</td><td>{transcript}</td><td>{related}</td></tr>')
    examples = "".join(f'<figure><img loading="lazy" src="{escape(row["image"])}"><figcaption>'
                       f'{format_time(row["time_ms"])} · {escape(row["text"])}</figcaption>'
                       + (f'<details><summary>边缘图</summary><img src="{escape(row["edges"])}"></details>'
                          if row.get("edges") else '') + '</figure>'
                       for row in result["ocr"].get("roi_examples", []))
    source = result["ocr"].get("source")
    source_text = SOURCE_LABELS.get(source, source or "未提取到可用字幕")
    no_subtitles = (f'<p>主字幕来源 · {escape(source_text)}</p>' if modern else
                    '<p>此模板关闭了字幕 OCR。</p>'
                    if result["ocr"]["status"].startswith("disabled") else '')
    candidates = result.get("frame_filter", {}).get("candidates", len(events))
    board_references = sum(len(event.get("board_content", {}).get("reference_frames", ())) for event in events)
    reference_detail = f'{board_references} 张早期板书可在对应主图下回查。' if board_references else ''
    intervals = result.get("watched_intervals_ms", [])
    ranges = "、".join(f"{format_time(a)}–{format_time(b)}" for a, b in intervals)
    detail = (f'<p>已分析的媒体区间 · {escape(ranges) or "无"}</p>'
              f'<p>从 {candidates} 张候选中保留 {len(events)} 张主图。{reference_detail}'
              '字幕时间与画面时间均为视频时间，识别内容可对照截图校对。</p>' if modern else
              '<p>候选截图可与字幕对照，OCR 文本可能需要校对。</p>')
    visual_title = "保留画面" if modern else "变化前后画面"
    extra_links = ('<a href="subtitle_tracks.json">各来源原字幕 JSON</a>'
                   '<a href="speech_transcript.srt">独立语音转写 SRT</a>'
                   '<a href="speech_transcript.json">独立语音转写 JSON</a>' if dual_tracks else '')
    speech_section = (f'<details><summary>独立语音转写，共 {len(speech)} 段</summary>'
                      '<p>仅含已经播放且有音频的时间段。识别出的说话内容保留原语言。</p>'
                      f'<ul>{_timed_cues(speech)}</ul></details>' if dual_tracks and speech else '')
    delivery = _delivery_summary(result.get("capture_delivery") or {})
    speech_review = _speech_review_summary(result.get("speech_review"))
    data = json.dumps({"times": [e["trigger_ms"] for e in events],
                       "scores": [e["metrics"]["score"] for e in events]}, ensure_ascii=False)
    title = escape(result["title"])
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>候选关键帧与字幕</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#182e3c;font:16px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:auto;padding:30px 24px}h1{font-size:28px;margin:0 0 6px}h2{font-size:22px}
.muted{color:#526b7a}.summary,.toolbar,article,section{background:white;border:1px solid #dbe4ea;border-radius:12px;padding:20px;margin:18px 0}
.summary{display:flex;flex-wrap:wrap;gap:30px}.summary strong{font-size:26px;color:#087b89}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}
figure{margin:12px 0}img{max-width:100%;display:block;border-radius:6px}figcaption{color:#526b7a;font-size:14px;margin-top:5px}
.event-title{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}.event-title span{font-size:14px;color:#526b7a}
.debug{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}summary{cursor:pointer;color:#087b89}pre{overflow:auto;font-size:13px}
input{font:inherit;padding:6px}input[type=search]{width:100%;max-width:500px}label{margin-right:14px}a{color:#087b89}svg{width:100%;height:100px}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px;border-bottom:1px solid #e4ebef}td:first-child{white-space:nowrap;font-size:14px}
.source{font-size:13px}.source + .source{margin-left:4px}td{vertical-align:top}td ul{margin:0;padding-left:1.25em}
.hidden{display:none}.files{display:flex;gap:18px;flex-wrap:wrap}@media(max-width:680px){.pair,.debug{grid-template-columns:1fr}main{padding:15px}td:first-child{white-space:normal}}
</style><main>
'''
    html += f'''<h1>{title}</h1><div class="muted">关键帧与字幕 · {format_time(result['range_ms'][0])}–{format_time(result['range_ms'][1])}</div>
<div class="summary"><div><strong>{len(events)}</strong> {'张保留画面' if modern else '组候选画面'}</div>
<div><strong>{len(subtitles)}</strong> 条字幕</div><div><strong>{result['elapsed_sec']:.1f}</strong> 秒处理耗时</div></div>
{detail}
<p><a href="#subtitle-section">跳到字幕与语音转写</a></p>
<div class="files"><a href="result.json">完整结果 JSON</a><a href="scores.csv">各项检测分数 CSV</a><a href="subtitles.srt">字幕 SRT</a><a href="subtitles.json">字幕 JSON</a>{extra_links}</div>
{delivery}
<section><h2>候选分布</h2><svg id="timeline" role="img" aria-label="候选画面在视频中的时间分布"></svg><p class="muted">每根线对应一组候选画面；横轴覆盖本次处理范围。</p></section>
<div class="toolbar"><label>显示分数至少 <input id="minimum" type="range" min="0" max="3" step="0.1" value="0"> <b id="scoreValue">0</b></label>
<span id="visible"></span><p class="muted">这里过滤展示。修改检测阈值后，重新运行才能改变候选生成结果。</p></div>
<h2>{visual_title}</h2>{''.join(cards)}
<section id="subtitle-section"><h2>字幕与文字区域</h2>{no_subtitles}{speech_review}<input id="search" type="search" placeholder="搜索提取的字幕">
<table><thead><tr>{subtitles_header}</tr></thead><tbody id="subtitles">{''.join(subtitle_rows)}</tbody></table>
{speech_section}<h3>文字行定位样例</h3>{examples}</section>'''
    html += f'''<script>const data={data};const start={result['range_ms'][0]},end={result['range_ms'][1]};
const svg=document.getElementById('timeline');svg.setAttribute('viewBox','0 0 1000 100');
data.times.forEach((t,i)=>{{const line=document.createElementNS('http://www.w3.org/2000/svg','line');
line.setAttribute('x1',20+960*(t-start)/Math.max(end-start,1));line.setAttribute('x2',line.getAttribute('x1'));
line.setAttribute('y1',85);line.setAttribute('y2',85-Math.min(70,10+data.scores[i]*20));line.setAttribute('stroke','#087b89');
const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent=(t/1000).toFixed(2)+' 秒 · '+data.scores[i].toFixed(2);line.append(title);svg.append(line);}});
const minimum=document.getElementById('minimum');function filter(){{let visible=0;document.querySelectorAll('.event').forEach(e=>{{const show=Number(e.dataset.score)>=Number(minimum.value);e.classList.toggle('hidden',!show);if(show)visible++;}});document.getElementById('scoreValue').textContent=minimum.value;document.getElementById('visible').textContent='显示 '+visible+' 组';}}minimum.addEventListener('input',filter);filter();
document.getElementById('search').addEventListener('input',e=>{{const query=e.target.value.trim().toLowerCase();document.querySelectorAll('#subtitles tr').forEach(r=>r.classList.toggle('hidden',!r.textContent.toLowerCase().includes(query)));}});
</script></main></html>'''
    (Path(output) / "report.html").write_text(html, encoding="utf-8")
