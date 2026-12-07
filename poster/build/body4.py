from assets import FIG_BUD

# --- 7a: bottom of column 2 ---
C2C = r'''
  <section>
    <h2><i>7</i><u><span class="q">Results &middot; part 1</span><span class="t2">The two channels, separated in a training run</span></u></h2>
    <div class="body">
      <table>
        <caption>Theorems 1 and 3 against the real sparse-averaging implementation driven on a <b>training</b> transformer. <span class="m"><i>m</i></span>=16, <span class="m"><i>p</i></span>=0.25, <b>no fitted parameters</b>. Max deviation over all 11 configurations: <b>3.2&times;10<sup>&minus;3</sup></b>.</caption>
        <thead><tr>
          <th class="send"><span class="m"><i>&phi;<sub>g</sub></i></span></th><th class="recv"><span class="m"><i>&phi;<sub>s</sub></i></span></th>
          <th>disagr.<br>meas.</th><th>Thm 1</th><th>mean shift<br>meas.</th><th>Thm 3</th>
        </tr></thead>
        <tbody>
          <tr><td class="m0">1.00</td><td class="m0">1.00</td><td class="zero">0.00000</td><td>0.00000</td><td>0.00000</td><td>0.00000</td></tr>
          <tr><td class="m0">0.50</td><td class="m0">1.00</td><td class="zero">0.00000</td><td>0.00000</td><td class="grow">0.06665</td><td>0.06667</td></tr>
          <tr><td class="m0">1.00</td><td class="m0">0.75</td><td>0.23539</td><td>0.23750</td><td>0.01243</td><td>0.01250</td></tr>
          <tr><td class="m0">0.50</td><td class="m0">0.50</td><td>0.49936</td><td>0.50000</td><td>0.03465</td><td>0.03333</td></tr>
        </tbody>
      </table>
      <p class="note">Row 2 is the whole paper in one line: at <span class="m"><span class="recv"><i>&phi;<sub>s</sub></i></span>=1</span> the retained disagreement is <b>0.00000</b> with half the replicas silent, while the mean shift is the largest in the table.</p>
    </div>
  </section>
'''

# --- 7b, 8, 9, scope: column 3 ---
C3 = r'''
  <section>
    <h2><i>7</i><u><span class="q">Results &middot; part 2</span><span class="t2">A fixed failure budget, moved between the paths</span></u></h2>
    <div class="body">
      <figure style="margin-top:0">''' + FIG_BUD + r'''
        <figcaption>Total failure held at <b>25%</b>; only <i>which path absorbs it</i> varies. <span class="m"><i>m</i></span>=16, 3 seeds. Validation loss tracks the predicted contraction <span class="m"><i>&psi;</i></span> at all five splits while the predicted displacement moves the <b>opposite</b> way, 0.0125&rarr;0.0222. Each seed is monotone across all five splits; three independent five-point orderings agreeing by chance has probability &asymp;5&times;10<sup>&minus;6</sup>. <b>No reading of the <span class="m"><i>&phi;<sub>s</sub></i>=1</span> corner predicts this opposing motion.</b></figcaption>
      </figure>
      <table>
        <caption><b>Theorem 4.</b> Direct enumeration over controlled overlap, <span class="m"><i>m</i></span>=16, <span class="m"><i>&phi;<sub>g</sub></i>=<i>&phi;<sub>s</sub></i></span>=0.5, 1.2&times;10<sup>5</sup> draws per cell; normalised by <span class="m"><i>v</i>/(<i>m</i>&minus;1)</span>.</caption>
        <thead><tr><th><span class="m"><i>&rho;</i></span></th><th>regime</th><th>meas.</th><th>formula</th><th><span class="m">&#120124;[<i>S</i>&prime;]/<i>S</i></span></th></tr></thead>
        <tbody>
          <tr><td class="m0">&minus;1</td><td>anti-correlated</td><td class="grow">1.00643</td><td>1.00000</td><td>0.46616</td></tr>
          <tr><td class="m0">0</td><td>independent</td><td class="grow">0.49690</td><td>0.50000</td><td>0.50005</td></tr>
          <tr><td class="m0">+1</td><td><span class="m"><i>G</i>=<i>R</i></span> &middot; doubly stoch.</td><td class="zero">0.00000</td><td>0.00000</td><td>0.53343</td></tr>
        </tbody>
      </table>
      <table>
        <caption><b>Theorem 5.</b> Matched to Agora, <span class="m"><i>m</i></span>=16; their logged 15/16 reduce-success band fixes the failure-only row. Arbitrary-weight simulation agrees to <b>0.3%</b>; the step identity holds to machine precision.</caption>
        <thead><tr><th>source of the dispersion</th><th><span class="m"><i>CV</i></span></th><th><span class="m"><i>&phi;<sub>g</sub></i></span> eff.</th></tr></thead>
        <tbody>
          <tr><td>15/16 reduce-success band</td><td>0.258</td><td>0.9375</td></tr>
          <tr><td>sample counts, <span class="m"><i>CV</i></span>=0.40</td><td>0.400</td><td class="grow">0.8621</td></tr>
          <tr><td>sample counts, <span class="m"><i>CV</i></span>=0.50</td><td>0.500</td><td class="grow">0.8000</td></tr>
        </tbody>
      </table>
      <table>
        <caption><b>Proposition 6.</b> Exhaustive over all 4930 subset pairs at <span class="m"><i>m</i></span>=5,&thinsp;6.</caption>
        <thead><tr><th>the round</th><th>push-sum&rsquo;s precondition</th><th><span class="m"><i>&delta;</i></span></th></tr></thead>
        <tbody>
          <tr><td><span class="m"><i>&phi;<sub>g</sub></i></span>=<span class="m"><i>&phi;<sub>s</sub></i></span>=1</td><td>holds</td><td>1/<span class="m"><i>m</i></span></td></tr>
          <tr><td><span class="send">send</span> incomplete</td><td><span class="m"><i>&pi;</i></span> not strictly positive</td><td class="grow">0</td></tr>
          <tr><td><span class="recv">receive</span> incomplete</td><td><span class="m"><i>&pi;</i></span> not unique</td><td class="grow">0</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section>
    <h2><i>8</i><u><span class="q">How this is useful</span><span class="t2">Four decisions it changes today</span></u></h2>
    <div class="body">
      <ol class="num">
        <li><b>Spend the reliability budget on <span class="recv">receive</span>, not <span class="send">send</span>.</b> Retries, replication and timeout slack on the scatter path buy contraction at <span class="m"><i>O</i>(1)</span>; on the gather path they buy displacement at <span class="m"><i>O</i>(1/<i>m</i>)</span>.</li>
        <li><b>Carry <span class="m"><i>p&phi;<sub>s</sub></i></span> in guarantees, not <span class="m"><i>p</i></span>.</b> A run losing a quarter of its returns averages <b>3.75%</b> of coordinates, not 5%. Composing with local SGD, <span class="m"><i>&eta;</i> &lt; <i>p&phi;<sub>s</sub></i>/[<i>c</i>(1&minus;<i>p&phi;<sub>s</sub></i>)<i>L</i>]</span>, <span class="m"><i>c</i>=2+<i>C</i>/2</span>.</li>
        <li><b>Report a staleness corrector with the disagreement it buys back.</b> Its cross-replica <span class="recv">spread</span> lands in the contraction channel, its <b>mean</b> in the displacement channel. Uncorrected averaging annihilates disagreement exactly at every delay tested; the tested EMA restores the mean to within 4% and <b>triples</b> the disagreement left standing.</li>
        <li><b>If the send channel matters, couple the two failures.</b> Have a replica that fails to contribute also <i>decline to adopt</i>: one client-side line drives <span class="m"><i>&rho;</i></span>&rarr;1 and zeroes the send channel at no communication cost. For weighted aggregation the same fix reads: weight <i>gradients</i> by samples, average <i>parameters</i> uniformly.</li>
      </ol>
    </div>
  </section>

  <section>
    <h2><i>9</i><u><span class="q">How this extends</span><span class="t2">Ranked by what is reachable</span></u></h2>
    <div class="body">
      <ol class="num">
        <li><b>Re-plot existing deployment data against <span class="m"><i>&phi;<sub>s</sub></i></span> alone.</b> Agora&rsquo;s participation threshold is measured on a <i>merged</i> metric, while their injection study already separates gather from return. Splitting the axis tests Theorem 1 at <b>zero experimental cost</b>, and is the single most informative next step.</li>
        <li><b>Measure the sample-count <span class="m"><i>CV</i></span> in a live run.</b> Theorem 5 turns one logged histogram into an effective <span class="m"><i>&phi;<sub>g</sub></i></span> and a consensus step multiplier. No system in this line reports it.</li>
        <li><b>A convergence rate in both parameters.</b> The identities are one round and exact; the step-size result is <i>sufficient</i>. A rate in <span class="m">(<i>p&phi;<sub>s</sub></i>, <i>&phi;<sub>g</sub></i>)</span> jointly needs the displacement recursion closed across rounds, which the same three identities support.</li>
        <li><b>Push-sum at <span class="m"><i>&delta;</i>=0</span>.</b> Proposition 6 removes the licence, not the algorithm. Open: whether a time-averaged <span class="m"><i>&delta;</i></span> over a window of rounds restores a usable bound.</li>
        <li><b>Correlated-failure design.</b> <span class="m"><i>&rho;</i></span> is set by the protocol, so there is a design problem: the cheapest coupling reaching a target <span class="m"><i>&rho;</i></span> without serialising the two phases.</li>
      </ol>
    </div>
  </section>

  <section>
    <h2><i>!</i><u><span class="q">Scope</span><span class="t2">What this does not claim</span></u></h2>
    <div class="body">
      <p style="font-size:5.3mm;line-height:1.45;color:var(--mute)">The step-size result is a <b>sufficient</b> condition: a step size tuned on nominal <span class="m"><i>p</i></span> exceeds it, which is a statement about the certificate, not a proof of instability. The identities are <b>one round</b>, exact for arbitrary fixed weights, not a convergence guarantee under heterogeneous objectives. The corrector trade-off is measured for the tested EMA and delays. The linear-in-<span class="m"><i>T</i></span> drift assumes weights that persist and correlate with deviations, and no deployment reports its weight <span class="m"><i>CV</i></span>, so those rows are illustrative. Training evidence is 45M parameters on WikiText-103 with replicas stepped sequentially in one process, which buys bit-reproducibility at the cost of scale.</p>
    </div>
  </section>
'''

FOOT = r'''
<footer>
  <div><b>Setting.</b> 45M small preset, 6 layers, <span class="m"><i>d</i></span>=512, block 512, GPT-2 tokenizer, tied embeddings, on WikiText-103; batch 8, AdamW at 3&times;10<sup>&minus;4</sup>, 600 warmup steps, cosine decay. Replicas stepped sequentially in one process for bit-reproducibility. A pre-registered prediction that the send path would dominate at small <span class="m"><i>m</i></span> is <b>falsified at every tested <span class="m"><i>m</i></span></b>, including <span class="m"><i>m</i></span>=4.</div>
  <div><b>References.</b> Beton et al., ICLR-W 2025 &middot; Ajanthan et al., AsyncMesh, 2026 &middot; Avraham et al., Agora, 2026 &middot; Hewa Koneputugodage et al., ICML 2026 &middot; Koloskova et al., ICML 2020 &middot; Assran et al., ICML 2019 &middot; Kempe et al., 2003 &middot; Fagnani &amp; Zampieri, 2008 &middot; Wei &amp; Shen, 2021 &middot; Upadhyay &amp; Hashemi, 2023 &middot; Maziane et al., 2026 &middot; Maranjyan &amp; Richt&aacute;rik, ICLR 2026.</div>
  <div><b>Every number here is traceable to one command.</b> Run manifests, per-run JSON, a verification script for each theorem, and camera-ready source are behind the left QR. Project page and contact behind the right one.</div>
</footer>
'''
