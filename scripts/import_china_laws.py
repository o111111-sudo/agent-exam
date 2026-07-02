#!/usr/bin/env python3
"""Import selected effective PRC laws from the official NPC database."""
import datetime as dt
import json
import re
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

BASE = "https://flk.npc.gov.cn"
LAWS = {
    "中华人民共和国民法典": "civil_code",
    "中华人民共和国刑法": "criminal_law",
    "中华人民共和国民事诉讼法": "civil_procedure_law",
    "中华人民共和国劳动合同法": "labor_contract_law",
    "中华人民共和国个人信息保护法": "personal_information_protection_law",
    "中华人民共和国公司法": "company_law",
}
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

def api(path, payload=None):
    data = json.dumps(payload).encode() if payload else None
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=120) as res:
        result = json.load(res)
    if result.get("code") != 200:
        raise RuntimeError(result)
    return result

def find(title):
    payload = {"searchRange":1,"sxrq":[],"gbrq":[],"searchType":1,"sxx":[3],"gbrqYear":[],"flfgCodeId":[],"zdjgCodeId":[],"searchContent":title,"orderByParam":{"order":"-1","sort":""},"pageNum":1,"pageSize":20}
    for row in api("/law-search/search/list", payload).get("rows", []):
        if re.sub(r"<[^>]+>", "", row["title"]) == title and row["sxx"] == 3:
            return row
    raise RuntimeError(f"未找到现行有效文本：{title}")

def paragraphs(docx):
    with zipfile.ZipFile(docx) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    result = []
    for p in root.findall(".//w:body/w:p", NS):
        text = "".join(n.text or "" for n in p.findall(".//w:t", NS)).strip()
        if text:
            result.append(re.sub(r"[\u00a0\u3000]+", " ", text))
    return result

def markdown(lines):
    out = []
    for text in lines:
        if re.match(r"^第[一二三四五六七八九十百千万零〇]+编(?:\s|$)", text): prefix = "## "
        elif re.match(r"^第[一二三四五六七八九十百千万零〇]+章(?:\s|$)", text): prefix = "### "
        elif re.match(r"^第[一二三四五六七八九十百千万零〇]+节(?:\s|$)", text): prefix = "#### "
        else: prefix = ""
        out.append(prefix + text)
    return "\n\n".join(out) + "\n"

def main():
    output = Path("docs/legal")
    output.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    manifest = []
    for title, slug in LAWS.items():
        row = find(title)
        query = urllib.parse.urlencode({"bbbs": row["bbbs"], "format": "docx"})
        url = api(f"/law-search/download/pc?{query}")["data"]["url"]
        temp = output / f"{slug}.docx"
        with urllib.request.urlopen(url, timeout=120) as res:
            temp.write_bytes(res.read())
        head = "\n".join(
            [
                "---",
                f'title: "{title}"',
                f'category: "{row["flxz"]}"',
                f'issuing_authority: "{row["zdjgName"]}"',
                f'promulgation_date: "{row["gbrq"]}"',
                f'effective_date: "{row["sxrq"]}"',
                'status: "有效"',
                'source: "国家法律法规数据库"',
                f'source_url: "{BASE}/#/detail?id={row["bbbs"]}"',
                f'source_id: "{row["bbbs"]}"',
                f'retrieved_at: "{today}"',
                "---",
                "",
                "",
            ]
        )
        (output / f"{slug}.md").write_text(head + markdown(paragraphs(temp)), encoding="utf-8")
        temp.unlink()
        manifest.append({"title":title,"file":f"{slug}.md","source_id":row["bbbs"],"promulgation_date":row["gbrq"],"effective_date":row["sxrq"],"status":"有效"})
        print(f"已恢复：{title}")
    (output / "manifest.json").write_text(json.dumps({"retrieved_at":today,"laws":manifest}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
