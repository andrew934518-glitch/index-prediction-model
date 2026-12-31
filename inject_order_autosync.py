"""
docs/quant_portfolio_report.html (1번 통합 주문 대시보드)에
var_cap.enc.json AES-256-GCM 자동 복호화 및 평가금 자동 채움 스크립트를 삽입하는 후처리 스크립트.
- 9번 VaR 대시보드와 동일한 localStorage 키(qv11_var_key)를 공유해 비밀번호 재입력 없이 자동 연동
"""

import re
from pathlib import Path

TARGET_HTML = Path("docs/quant_portfolio_report.html")
START_MARK = "<!-- QV11_ORDER_AUTOSYNC_START -->"
END_MARK = "<!-- QV11_ORDER_AUTOSYNC_END -->"

INJECT_BLOCK = f"""{START_MARK}
<style>
  #qvOrderSyncBar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px;
    background: #141b22; border: 1px solid #26384a; border-radius: 7px;
    padding: 5px 9px; margin: 0 0 8px 0; font-size: 10px; color: #c9d1d9;
  }}
  #qvOrderSyncBar .qv-left {{ display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  #qvOrderSyncBar .qv-right {{ display: inline-flex; align-items: center; gap: 5px; flex-wrap: wrap; }}
  #qvOrderSyncBar .qv-pill {{
    font-size: 9.4px; font-weight: 700; padding: 2px 7px; border-radius: 5px; cursor: pointer;
    border: 1px solid #354150; background: #192028; color: #8b949e;
  }}
  #qvOrderSyncBar .qv-pill.ok {{ border-color: #244a34; background: #16261d; color: #3fb950; }}
  #qvOrderSyncBar .qv-pill.warn {{ border-color: #4c3f1d; background: #262115; color: #e3b341; }}
  #qvOrderSyncBar .qv-pill.err {{ border-color: #5a2626; background: #2b1818; color: #ff7b72; }}
  #qvOrderSyncBar .qv-key {{
    width: 122px; background: #0f1318; border: 1px solid #354150; border-radius: 4px;
    color: #f3f3f3; font-size: 9.8px; padding: 3px 6px;
  }}
  #qvOrderSyncBar .qv-btn {{
    border: 1px solid #2f5b41; background: #16261d; color: #3fb950;
    font-size: 9.4px; font-weight: 700; padding: 3px 8px; border-radius: 4px; cursor: pointer;
  }}
</style>
<script>
(function () {{
  const KEY_STORAGE = 'qv11_var_key';
  let encCache = null;
  let lastDecoded = null;
  let isApplying = false;

  function b64ToBytes(b64) {{
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }}

  async function decryptPayload(encObj, passphrase) {{
    const enc = new TextEncoder();
    const km = await crypto.subtle.importKey('raw', enc.encode(passphrase), 'PBKDF2', false, ['deriveKey']);
    const aesKey = await crypto.subtle.deriveKey(
      {{ name: 'PBKDF2', salt: b64ToBytes(encObj.salt), iterations: encObj.iter || 200000, hash: 'SHA-256' }},
      km,
      {{ name: 'AES-GCM', length: 256 }},
      false,
      ['decrypt']
    );
    const plain = await crypto.subtle.decrypt(
      {{ name: 'AES-GCM', iv: b64ToBytes(encObj.iv) }},
      aesKey,
      b64ToBytes(encObj.ct)
    );
    return JSON.parse(new TextDecoder().decode(plain));
  }}

  function fmtKRW(v) {{
    return '₩' + Math.round(Number(v) || 0).toLocaleString('ko-KR');
  }}

  function getContextHint(el) {{
    const parts = [el.id || '', el.name || '', el.placeholder || '', el.getAttribute('aria-label') || ''];
    if (el.id) {{
      const lbl = document.querySelector('label[for="' + el.id + '"]');
      if (lbl) parts.push(lbl.textContent || '');
    }}
    let box = el.parentElement;
    for (let i = 0; i < 2 && box; i++) {{
      const inputsInBox = box.querySelectorAll('input').length;
      if (inputsInBox === 1) {{
        parts.push((box.textContent || '').slice(0, 120));
        break;
      }}
      box = box.parentElement;
    }}
    return parts.join(' ').toLowerCase();
  }}

  function setInputVal(el, val) {{
    if (!el || typeof val !== 'number' || !isFinite(val)) return false;
    el.value = String(Math.round(val));
    el.dispatchEvent(new Event('input', {{ bubbles: true }}));
    el.dispatchEvent(new Event('change', {{ bubbles: true }}));
    return true;
  }}

  function applyDecodedToInputs(decoded) {{
    isApplying = true;
    let matched = 0;
    const inputs = Array.from(document.querySelectorAll('input')).filter(
      el => el.id !== 'qvOrderSyncKey' && (el.type === 'number' || el.type === 'text')
    );

    const hasBreakdown = typeof decoded.isa_krw === 'number' && typeof decoded.dbmf_krw === 'number';
    const isaVal = hasBreakdown ? decoded.isa_krw : decoded.total_krw;
    const dbmfVal = typeof decoded.dbmf_krw === 'number' ? decoded.dbmf_krw : 0;
    const ctaVal = typeof decoded.cta_krw === 'number' ? decoded.cta_krw : 0;

    for (const el of inputs) {{
      const hint = getContextHint(el);
      // 환율 · 비중 · 밴드 · 추가입금 칸은 건드리지 않음
      if (/환율|usdkrw|fx|rate|밴드|band|비중|pct|신규|추가|입금|new_cash|add/.test(hint)) continue;

      if (/dbmf/.test(hint)) {{
        if (setInputVal(el, dbmfVal)) matched++;
      }} else if (/\\bcta\\b|cta/.test(hint)) {{
        if (setInputVal(el, ctaVal)) matched++;
      }} else if (/isa|한투|코어|core/.test(hint)) {{
        if (setInputVal(el, isaVal)) matched++;
      }} else if (/총|total|평가|자본|capital|portfolio/.test(hint)) {{
        if (setInputVal(el, decoded.total_krw)) matched++;
      }}
    }}
    isApplying = false;
    return matched;
  }}

  function mountBar() {{
    if (document.getElementById('qvOrderSyncBar')) return;
    const host = document.querySelector('.card') || document.body;
    const bar = document.createElement('div');
    bar.id = 'qvOrderSyncBar';
    bar.innerHTML = `
      <div class="qv-left">
        <span id="qvOrderSyncPill" class="qv-pill warn" title="클릭 시 실계좌 금액 복원 또는 비밀번호 변경">🔒 실계좌 자동연동 확인 중...</span>
        <span id="qvOrderSyncSummary" style="color:#8b949e; font-size:9.3px;"></span>
      </div>
      <div class="qv-right" id="qvOrderSyncKeyBox" style="display:none;">
        <input id="qvOrderSyncKey" class="qv-key" type="password" placeholder="자동연동 비밀번호" />
        <button id="qvOrderSyncBtn" class="qv-btn" type="button">연동</button>
      </div>
    `;
    const head = host.querySelector('.head');
    if (head && head.nextSibling) {{
      host.insertBefore(bar, head.nextSibling);
    }} else {{
      host.insertBefore(bar, host.firstChild);
    }}

    document.getElementById('qvOrderSyncPill').addEventListener('click', () => {{
      if (lastDecoded) {{
        applyDecodedToInputs(lastDecoded);
        setStatus('ok', `🔓 실계좌 자동연동됨 (${{(lastDecoded.updated_kst || '').replace(' KST', '')}})`);
        return;
      }}
      const kb = document.getElementById('qvOrderSyncKeyBox');
      kb.style.display = kb.style.display === 'none' ? 'inline-flex' : 'none';
      if (kb.style.display !== 'none') document.getElementById('qvOrderSyncKey').focus();
    }});

    const doManualUnlock = async () => {{
      const pw = (document.getElementById('qvOrderSyncKey').value || '').trim();
      if (!pw) return;
      await unlockWithKey(pw, true);
    }};
    document.getElementById('qvOrderSyncBtn').addEventListener('click', doManualUnlock);
    document.getElementById('qvOrderSyncKey').addEventListener('keydown', (e) => {{
      if (e.key === 'Enter') doManualUnlock();
    }});

    // 사용자가 금액을 직접 바꿔 가상 시뮬레이션하면 배지에 안내 표시
    document.addEventListener('input', (e) => {{
      if (isApplying || !lastDecoded) return;
      if (e.target && e.target.tagName === 'INPUT' && e.target.id !== 'qvOrderSyncKey') {{
        setStatus('warn', '✏️ 가상 시뮬레이션 중 (클릭 시 실계좌 복원)');
      }}
    }});
  }}

  function setStatus(cls, text, summary) {{
    const pill = document.getElementById('qvOrderSyncPill');
    const sumEl = document.getElementById('qvOrderSyncSummary');
    if (pill) {{
      pill.className = 'qv-pill ' + cls;
      pill.textContent = text;
    }}
    if (sumEl && summary !== undefined) {{
      sumEl.textContent = summary;
    }}
  }}

  async function unlockWithKey(passphrase, saveKey) {{
    if (!encCache) {{
      try {{
        const r = await fetch('./var_cap.enc.json?t=' + Date.now(), {{ cache: 'no-store' }});
        if (r.ok) encCache = await r.json();
      }} catch (_) {{}}
    }}
    if (!encCache) {{
      setStatus('warn', '🔒 암호화 파일 대기 (수동 입력)', '');
      return;
    }}
    try {{
      const decoded = await decryptPayload(encCache, passphrase);
      if (!decoded || typeof decoded.total_krw !== 'number') throw new Error('invalid');
      if (saveKey) localStorage.setItem(KEY_STORAGE, passphrase);
      lastDecoded = decoded;
      const cnt = applyDecodedToInputs(decoded);
      const dt = (decoded.updated_kst || '').replace(' KST', '');
      const sumTxt = (typeof decoded.isa_krw === 'number')
        ? `총 ${{fmtKRW(decoded.total_krw)}} (ISA ${{fmtKRW(decoded.isa_krw)}} · DBMF ${{fmtKRW(decoded.dbmf_krw)}} · CTA ${{fmtKRW(decoded.cta_krw)}})`
        : `총 ${{fmtKRW(decoded.total_krw)}}`;
      document.getElementById('qvOrderSyncKeyBox').style.display = 'none';
      document.getElementById('qvOrderSyncKey').value = '';
      setStatus('ok', `🔓 실계좌 자동연동됨 (${{dt}})` + (cnt === 0 ? ' · 칸 미매칭' : ''), sumTxt);
    }} catch (_) {{
      document.getElementById('qvOrderSyncKeyBox').style.display = 'inline-flex';
      setStatus('err', '❌ 비밀번호 확인 필요', '');
    }}
  }}

  async function init() {{
    mountBar();
    const saved = localStorage.getItem(KEY_STORAGE) || '';
    if (saved) {{
      await unlockWithKey(saved, false);
    }} else {{
      document.getElementById('qvOrderSyncKeyBox').style.display = 'inline-flex';
      setStatus('warn', '🔒 비밀번호 1회 입력 필요 (VaR와 공유)', '');
    }}
  }}

  if (document.readyState === 'loading') {{
    document.addEventListener('DOMContentLoaded', init);
  }} else {{
    init();
  }}
}})();
</script>
{END_MARK}"""


def main() -> None:
    if not TARGET_HTML.exists():
        print(f"[SKIP] {TARGET_HTML} 없음 — 자동연동 스크립트 삽입을 건너뜁니다.")
        return

    html = TARGET_HTML.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START_MARK) + r".*?" + re.escape(END_MARK), re.DOTALL)
    if pattern.search(html):
        updated = pattern.sub(INJECT_BLOCK, html)
    elif "</body>" in html:
        updated = html.replace("</body>", f"{INJECT_BLOCK}\n</body>", 1)
    else:
        updated = html + "\n" + INJECT_BLOCK

    TARGET_HTML.write_text(updated, encoding="utf-8")
    print(f"[OK] Injected encrypted auto-sync bar into {TARGET_HTML}")


if __name__ == "__main__":
    main()
