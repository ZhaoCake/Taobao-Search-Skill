"""Read product description images through PaddleOCR's asynchronous jobs API."""

from __future__ import annotations

import json
import os
import time
from urllib.parse import urlsplit

import requests

JOB_URL = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
MAX_IMAGES = 10


def _detail_images(page) -> list[str]:
    # Scroll only the description into view to trigger lazy loading, then
    # restore the original position for the next SKU command.
    return page.evaluate("""async () => {
        const original = window.scrollY;
        const selector = [
            '#description', '#desc', '#J_DivItemDesc', '#J_ItemDesc',
            '#J_Desc', '#J_Detail', '#detail-description',
            '[class*="description--"]', '[class*="descV8"]', '[class*="descContent"]',
            '[class*="detailDesc"]', '[class*="detailContent"]'
        ].join(',');
        const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
        try {
            const tab = [...document.querySelectorAll('a,button,[role=tab]')]
                .find(el => /^(商品详情|图文详情|商品描述)$/.test(el.innerText.trim()));
            const root = document.querySelector(selector);
            if (!root && !tab) return [];
            (root || tab).scrollIntoView();
            const imageSelector = selector.split(',').map(s => s + ' img').join(',');
            for (let attempt = 0; attempt < 10; attempt++) {
                await wait(250);
                if (document.querySelector(imageSelector)) break;
            }
            const images = [];
            for (const img of document.querySelectorAll(imageSelector)) {
                const src = img.dataset.src || img.dataset.lazySrc ||
                    img.dataset.original || img.getAttribute('data-ks-lazyload') ||
                    img.currentSrc || img.src;
                if (src && !src.startsWith('data:')) {
                    images.push(new URL(src, document.baseURI).href);
                }
            }
            return [...new Set(images)];
        } finally {
            window.scrollTo(0, original);
        }
    }""")


def _is_product_url(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc.endswith(
        (".alicdn.com", ".taobaocdn.com", ".tbcdn.cn")
    )


def _get_json(response: requests.Response) -> dict:
    if response.status_code != 200:
        raise ValueError("unexpected response")
    return response.json()["data"]


def _recognize(url: str, token: str) -> str:
    headers = {"Authorization": f"bearer {token}"}
    payload = {
        "fileUrl": url,
        "model": "PaddleOCR-VL-1.8",
        "optionalPayload": {
            "useDocOrientationClassify": False,
            "useDocUnwarping": False,
            "useChartRecognition": False,
        },
    }
    response = requests.post(JOB_URL, headers=headers, json=payload,
                             timeout=20, allow_redirects=False)
    job_id = _get_json(response)["jobId"]
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        response = requests.get(f"{JOB_URL}/{job_id}", headers=headers,
                                timeout=15, allow_redirects=False)
        job = _get_json(response)
        if job["state"] == "done":
            result_url = job["resultUrl"]["jsonUrl"]
            if urlsplit(result_url).scheme != "https":
                raise ValueError("invalid result URL")
            # The signed result URL does not need the API token.
            result = requests.get(result_url, timeout=30)
            result.raise_for_status()
            pages = []
            for line in result.content.decode("utf-8").splitlines():
                if line.strip():
                    for layout in json.loads(line)["result"]["layoutParsingResults"]:
                        pages.append(layout["markdown"]["text"])
            return "\n\n".join(pages).strip()
        if job["state"] not in ("pending", "running"):
            raise ValueError("OCR job failed")
        time.sleep(5)
    raise TimeoutError("OCR job timed out")


def read_detail_images(page) -> dict:
    token = os.getenv("PADDLEOCR_TOKEN", "").strip()
    if not token:
        return {"status": "missing_token"}
    try:
        urls = _detail_images(page)
    except Exception:
        return {"status": "collection_failed"}
    if not urls:
        return {"status": "no_images"}

    images = []
    for index, url in enumerate(urls[:MAX_IMAGES], 1):
        try:
            if not _is_product_url(url):
                images.append({"index": index, "error": "unsupported_url"})
                continue
            text = _recognize(url, token)
        except (requests.RequestException, ValueError, KeyError, TypeError, TimeoutError):
            # Never include raw exceptions or service responses in agent output.
            images.append({"index": index, "error": "recognition_failed"})
            continue
        images.append({"index": index, "text": text})
    complete = len(urls) == len(images) and all(item.get("text") for item in images)
    return {"status": "complete" if complete else "partial",
            "total_images": len(urls), "images": images}
