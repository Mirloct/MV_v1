// Live check of any generated page: console/page errors, failed requests,
// broken images, dead #anchors, unlabeled buttons, horizontal overflow at
// 1366 and 390 px, then clicks every visible button, tab, summary and #link.
// Usage: node tools/live_page_check.cjs page.html [...]; exits 1 on any issue.
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const path = require('path');
(async () => {
  const b = await chromium.launch({executablePath: process.env.CHROME_PATH || undefined});
  let failed = false;
  for (const f of process.argv.slice(2)) {
    const issues = []; const stats = {};
    for (const width of [1366, 390]) {
      const ctx = await b.newContext({viewport: {width, height: 900}, acceptDownloads: true});
      const p = await ctx.newPage();
      p.on('pageerror', e => issues.push(`[${width}] pageerror ${e.message}`));
      p.on('console', m => { if (m.type() === 'error') issues.push(`[${width}] console ${m.text().slice(0, 160)}`); });
      p.on('requestfailed', r => { if (!/fonts\.(googleapis|gstatic)/.test(r.url())) issues.push(`[${width}] requestfailed ${r.url().slice(0, 120)}`); });
      await p.goto('file://' + path.resolve(f), {waitUntil: 'load'});
      await p.waitForTimeout(500);
      const info = await p.evaluate(() => {
        const imgs = [...document.images];
        const broken = imgs.filter(i => !i.complete || i.naturalWidth === 0).map(i => (i.alt || i.src).slice(0, 60));
        const anchors = [...document.querySelectorAll('a[href^="#"]')].map(a => a.getAttribute('href')).filter(h => h.length > 1);
        const dead = anchors.filter(h => !document.getElementById(decodeURIComponent(h.slice(1))) && !document.getElementsByName(h.slice(1)).length);
        const emptyBtns = [...document.querySelectorAll('button')].filter(x => !x.innerText.trim() && !x.getAttribute('aria-label') && !x.title).length;
        return {imgs: imgs.length, broken, anchors: anchors.length, deadAnchors: [...new Set(dead)],
                buttons: document.querySelectorAll('button').length, tabs: document.querySelectorAll('[role=tab]').length,
                details: document.querySelectorAll('details').length, emptyBtns,
                overflow: document.documentElement.scrollWidth - innerWidth, title: document.title};
      });
      stats[width] = info;
      if (info.broken.length) issues.push(`[${width}] broken images ${info.broken.join(';')}`);
      if (info.deadAnchors.length) issues.push(`[${width}] dead anchors ${info.deadAnchors.join(' ')}`);
      if (info.overflow > 2) issues.push(`[${width}] horizontal overflow ${info.overflow}px`);
      if (info.emptyBtns) issues.push(`[${width}] ${info.emptyBtns} unlabeled buttons`);
      let clicked = 0;
      const handles = await p.$$('button, [role=tab], summary, a[href^="#"]');
      for (const h of handles) {
        if (!(await h.isVisible().catch(() => false)) || await h.isDisabled().catch(() => true)) continue;
        const label = ((await h.innerText().catch(() => '')) || '').trim().slice(0, 40);
        const dl = p.waitForEvent('download', {timeout: 800}).catch(() => null);
        try { await h.click({timeout: 2000}); clicked++; } catch (e) { issues.push(`[${width}] click failed "${label}": ${e.message.split('\n')[0]}`); }
        await dl; await p.keyboard.press('Escape').catch(() => {}); await p.waitForTimeout(60);
      }
      stats[width].clicked = clicked;
      await ctx.close();
    }
    if (issues.length) failed = true;
    console.log(JSON.stringify({file: path.basename(f), stats: stats[1366], clicked390: stats[390].clicked,
      overflow390: stats[390].overflow, issues: [...new Set(issues)]}, null, 1));
  }
  await b.close();
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });
