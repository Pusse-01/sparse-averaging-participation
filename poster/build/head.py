HEAD = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Which Half of Participation Does the Sparse-Averaging Contraction Need?</title>
<style>
  :root{
    --pw:841mm; --ph:1189mm; --s:1;
    --ink:#111821; --mute:#5c6673; --rule:#d2d9e1; --panel:#f6f8fa; --panel2:#eef2f6;
    --recv:#0f6080; --send:#bf5b14; --ok:#1a6b4a; --hi:#fff6e5;
    --sans:"Inter","Helvetica Neue",Helvetica,Arial,sans-serif;
    --serif:"Latin Modern Roman","Computer Modern",Charter,Georgia,"Times New Roman",serif;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#fff;-webkit-print-color-adjust:exact;print-color-adjust:exact;
       font-family:var(--sans);color:var(--ink);-webkit-font-smoothing:antialiased}
  .wrap{overflow:hidden;padding:0}
  .frame{width:calc(841mm * var(--s));height:calc(1189mm * var(--s));overflow:hidden;margin:0 auto}
  .sheet{width:841mm;height:1189mm;background:#fff;transform-origin:top left;transform:scale(var(--s));
         padding:15mm 15mm 9mm;display:flex;flex-direction:column;position:relative;overflow:hidden}

  /* ---------- header ---------- */
  header{display:grid;grid-template-columns:1fr 116mm;gap:9mm;align-items:start;
         border-bottom:1.1mm solid var(--ink);padding-bottom:5.4mm}
  h1{font-size:22.6mm;line-height:1.05;letter-spacing:-.026em;font-weight:760;text-wrap:balance}
  h1 em{font-style:normal;color:var(--recv)}
  .byline{margin-top:4.6mm;font-size:7.2mm;font-weight:600}
  .affil{font-size:6.1mm;color:var(--mute);margin-top:1.3mm;line-height:1.45}
  .venue{margin-top:3.6mm;display:inline-block;font-size:5.4mm;font-weight:650;letter-spacing:.055em;
         text-transform:uppercase;color:#fff;background:var(--ink);padding:1.7mm 3.4mm;border-radius:1mm}
  .qrs{display:grid;grid-template-columns:1fr 1fr;gap:6mm}
  .qr{text-align:center}
  .qr svg{width:100%;height:auto;display:block;margin:0 auto}
  .qr div{font-size:4.1mm;color:var(--mute);margin-top:1.8mm;line-height:1.3;font-weight:550}
  .qr div b{color:var(--ink);font-weight:700;display:block;font-size:4.5mm;margin-bottom:.6mm}

  /* ---------- hook ---------- */
  .hook{margin-top:6mm;background:var(--ink);color:#fff;border-radius:2.2mm;padding:6.4mm 8.4mm;
        display:grid;grid-template-columns:1fr auto 1fr;gap:8.4mm;align-items:center}
  .hook .lab{font-size:6.1mm;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:#8fb6c9}
  .hook p{font-size:7.1mm;line-height:1.4;margin-top:2.4mm;color:#dfe7ee}
  .hook p b{color:#fff}
  .hookeq{font-family:var(--serif);font-size:16mm;white-space:nowrap;text-align:center;padding:0 2mm}
  .hookeq .idx{color:#ffc46b;font-weight:700}
  .hookeq .non{color:#ff9d7a;font-weight:700}
  .hookeq small{display:block;font-family:var(--sans);font-size:4.9mm;color:#9fb0bf;margin-top:2.8mm;letter-spacing:.03em}

  /* ---------- columns ---------- */
  main{margin-top:5.6mm;display:grid;grid-template-columns:repeat(3,1fr);gap:7mm;flex:1;min-height:0}
  .col{display:flex;flex-direction:column;gap:6mm}
  .act{font-size:5.3mm;font-weight:600;letter-spacing:.02em;color:var(--mute);line-height:1.3;
       border-bottom:.6mm solid var(--ink);padding-bottom:2mm;margin-bottom:.6mm}
  .act b{display:block;font-size:6.2mm;font-weight:800;letter-spacing:.08em;text-transform:uppercase;
       color:var(--ink);margin-bottom:.9mm}
  section{border:.42mm solid var(--rule);border-radius:2mm;overflow:hidden;background:#fff}
  section>h2{font-size:6.5mm;font-weight:700;letter-spacing:.04em;text-transform:uppercase;
             padding:3mm 4.2mm;background:var(--panel2);border-bottom:.42mm solid var(--rule);
             display:flex;gap:2.6mm;align-items:baseline}
  section>h2 i{font-style:normal;color:var(--mute);font-weight:800}
  section>h2 .m,section>h2 .m *{text-transform:none;letter-spacing:0}
  .body{padding:4.4mm 4.4mm 4.8mm}
  p,li{font-size:6.2mm;line-height:1.46}
  p+p{margin-top:2.8mm}
  .lede{font-weight:600}
  ul{margin:2.4mm 0 0 4.6mm}
  li+li{margin-top:1.9mm}
  b{font-weight:680}
  .recv{color:var(--recv);font-weight:700}
  .send{color:var(--send);font-weight:700}

  /* ---------- math ---------- */
  .m{font-family:var(--serif);line-height:1.5}
  .m i{font-style:italic}
  .eq{margin:3.4mm 0;text-align:center;font-size:7.6mm}
  .eq.sm{font-size:6.7mm}
  .eq.lg{font-size:8.6mm}
  .frac{display:inline-block;vertical-align:-.52em;text-align:center;margin:0 .14em}
  .frac>u{display:block;border-bottom:.055em solid currentColor;padding:0 .22em;text-decoration:none}
  .frac>s{display:block;padding:0 .22em;text-decoration:none}
  sub,sup{font-size:.63em;line-height:0}
  .idn{font-family:var(--sans);font-weight:800;color:var(--ink)}
  .note{font-size:5.4mm;color:var(--mute);line-height:1.42;margin-top:2.6mm}
  .thm{border-left:1.4mm solid var(--ink);padding-left:4mm;margin-top:3.4mm}
  .thm .tag{font-size:5.3mm;font-weight:750;letter-spacing:.06em;text-transform:uppercase;color:var(--ink)}

  /* ---------- callouts ---------- */
  .key{background:var(--hi);border-left:1.5mm solid #e0a33a;padding:3.4mm 4mm;border-radius:0 1.4mm 1.4mm 0;margin-top:3.2mm}
  .key .t{font-size:5.5mm;font-weight:750;letter-spacing:.06em;text-transform:uppercase;color:#8a5c10;margin-bottom:1.6mm}
  .key p{font-size:6.2mm}
  .scope{background:var(--panel);border:.42mm solid var(--rule);border-left-color:var(--rule)}
  .scope .t{color:var(--mute)}
  .quote{background:var(--panel);border-radius:1.6mm;padding:3.2mm 4mm;margin-top:2.8mm}
  .quote .m{font-size:6.8mm}
  .quote cite{display:block;font-style:normal;font-size:5.4mm;color:var(--mute);margin-top:1.8mm;line-height:1.4}

  /* ---------- tables ---------- */
  table{width:100%;border-collapse:collapse;margin-top:3.2mm;font-size:5.85mm}
  caption{caption-side:top;text-align:left;font-size:5.4mm;color:var(--mute);padding-bottom:2mm;line-height:1.4}
  th{font-weight:700;text-align:right;padding:1.8mm 1.5mm;border-bottom:.42mm solid var(--ink);font-size:5.3mm}
  th:first-child,td:first-child{text-align:left}
  td{text-align:right;padding:1.5mm;border-bottom:.3mm solid var(--rule);font-variant-numeric:tabular-nums}
  tr:last-child td{border-bottom:none}
  .zero{color:var(--recv);font-weight:750;background:#e7f1f5}
  .grow{color:var(--send);font-weight:650}
  .m0{font-family:var(--serif)}

  figure{margin-top:2.4mm}
  figure svg{width:100%;height:auto;display:block}
  figcaption{font-size:5.4mm;color:var(--mute);line-height:1.42;margin-top:2mm}

  .rule{font-size:6.8mm;line-height:1.48}
  .rule ol{margin:0 0 0 8mm}
  .rule li{font-size:6.8mm;font-weight:600}
  .rule li+li{margin-top:2.6mm}
  ol.num{margin:0 0 0 7.4mm}
  ol.num li{margin-bottom:2.4mm}
  ol.num li:last-child{margin-bottom:0}

  footer{margin-top:4.6mm;border-top:.42mm solid var(--rule);padding-top:3.2mm;
         display:grid;grid-template-columns:1fr 1fr 1fr;gap:7mm;font-size:5mm;color:var(--mute);line-height:1.44}
  footer b{color:var(--ink);font-weight:680}

  @media print{
    @page{size:var(--pw) var(--ph);margin:0}
    .wrap{padding:0;overflow:visible}
    .frame{margin:0 auto}
  }
</style></head><body>
<div class="wrap"><div class="frame"><div class="sheet">
'''
