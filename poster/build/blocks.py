from assets import FIG_SCH, FIG_BUD

B = []
def add(id, html): B.append((id, html))

add("two", r'''
  <section>
    <h2><i>1</i> Participation is two events, not one</h2>
    <div class="body">
      <figure style="margin-top:0;width:88%;margin-left:auto;margin-right:auto">''' + FIG_SCH + r'''
        <figcaption>A round has a <span class="send">gather</span> phase and a <span class="recv">scatter</span> phase, and each fails on its own. Theory assumes <b>neither</b> box occurs. Deployment logs them as separate counters: Agora, a permissionless 8.6B-parameter run, records &ldquo;reduce success&rdquo; and &ldquo;averaging success&rdquo; independently.</figcaption>
      </figure>
      <div class="key">
        <div class="t">The question nobody asks</div>
        <p>Node 5 contributes but never adopts. Node 4 adopts but never contributes. <b>Do these two cost the same?</b> Every published guarantee answers <i>yes</i> by construction, because a single scalar stands for both.</p>
      </div>
    </div>
  </section>''')

add("fixed", r'''
  <section>
    <h2><i>2</i> What the standard framework fixes in advance</h2>
    <div class="body">
      <p class="lede">This is not an unstudied case. It is a case the dominant framework <b>cannot express</b>.</p>
      <p>Sparse parameter averaging (Beton et al. 2025), deployed asynchronously (AsyncMesh 2026) and permissionlessly at 8.6B (Agora 2026), takes its guarantees from one place: a round is multiplication by a mixing matrix <span class="m"><i>W</i></span>, and disagreement is bounded by its spectral gap. Partial participation, dropout and staleness all enter as <i>weaker mixing</i>.</p>
      <div class="quote">
        <div class="m">Koloskova et al. (ICML 2020), Definition 1 requires <i>W</i> symmetric <b>and</b> doubly stochastic:<br>
        <span style="font-size:1.22em"><i>W</i><b>1</b> = <b>1</b> &nbsp;&nbsp;and&nbsp;&nbsp; <b>1</b><sup>&#8868;</sup><i>W</i> = <b>1</b><sup>&#8868;</sup></span></div>
        <cite>The first says every replica adopts an average. <b>The second <i>is</i> mean preservation.</b> Koloskova et al. themselves flag that requiring symmetry makes their setting less general than the directed / push-sum line.</cite>
      </div>
      <p style="margin-top:3mm">Separate the phases and double stochasticity is gone: columns of non-contributing replicas sum below one. So the send channel is not merely unstudied, <b>it is zero by assumption, and no contraction factor can express it.</b> Tightening a spectral gap cannot recover a quantity the model has set to zero.</p>
      <p class="note">Non-mean-preserving consensus is classical (Fagnani &amp; Zampieri 2008); we claim no novelty for the phenomenon. Nearest quantitative neighbour: federated learning over noisy channels finds <b>downlink noise more damaging than uplink</b> (Wei &amp; Shen 2021; Upadhyay &amp; Hashemi 2023), the channel-noise analogue of what we prove for <i>participation</i>. Soft-DSGD bounds mean displacement by disagreement, but assumes a symmetric failure matrix by channel reciprocity: the same assumption again.</p>
    </div>
  </section>''')

add("why", r'''
  <section>
    <h2><i>3</i> Three decisions are being made blind</h2>
    <div class="body">
      <ul style="margin-left:4.4mm">
        <li><b>Reliability is bought, not given.</b> Operators choose where to spend retries, replication and timeout slack. If the phases cost differently, the budget has a correct split and nobody knows it.</li>
        <li><b>The guarantee&rsquo;s own constant is wrong.</b> Effective sparsity is <span class="m"><i>p&phi;<sub>s</sub></i></span>, not <span class="m"><i>p</i></span>, so a step size certified at nominal <span class="m"><i>p</i></span> sits outside its admissible range.</li>
        <li><b>Correctors are tuned on loss.</b> Loss cannot separate a corrector that restores the <i>mean</i> from one that restores <i>agreement</i>, and the two are different channels.</li>
      </ul>
    </div>
  </section>''')

add("op", r'''
  <section>
    <h2><i>4</i> The incomplete averaging operator</h2>
    <div class="body">
      <p><span class="m"><i>m</i></span> replicas, weights <span class="m"><i>w<sub>i</sub></i> &isin; &#8477;<sup><i>d</i></sup></span>, local steps between rounds. Each round a <span class="m"><i>p</i></span>-fraction of coordinates is selected; fix one. Let <span class="m"><i>&delta;<sub>i</sub></i> = <i>w<sub>i</sub></i> &minus; <i>w&#772;</i></span>, so <span class="m">&sum;<i>&delta;<sub>i</sub></i> = 0</span>, and <span class="m"><i>S</i> = &sum;<i>&delta;<sub>i</sub></i><sup>2</sup></span>. Draw <span class="send m"><i>G</i></span>, <span class="m">|<i>G</i>|=<i>&phi;<sub>g</sub>m</i></span>, the replicas reaching the reducer, and <span class="recv m"><i>R</i></span>, <span class="m">|<i>R</i>|=<i>&phi;<sub>s</sub>m</i></span>, those receiving the result, <b>uniformly and independently</b>.</p>
      <div class="eq m">
        <i>a</i> = <i>w&#772;</i> + <i>b</i>, &nbsp;&nbsp;
        <i>b</i> = <span class="frac"><u>1</u><s>|<i>G</i>|</s></span> &sum;<sub><i>i</i>&isin;<i>G</i></sub> <i>&delta;<sub>i</sub></i>, &nbsp;&nbsp;
        <i>w</i>&prime;<sub><i>i</i></sub> = <i>a</i> &nbsp;(<i>i</i>&isin;<i>R</i>), &nbsp; <i>w<sub>i</sub></i> &nbsp;else
      </div>
      <p class="note" style="margin-top:0"><span class="m"><i>&phi;<sub>g</sub></i>=<i>&phi;<sub>s</sub></i>=1</span> recovers the standard operator. Everything that follows is <b>exact for arbitrary fixed <span class="m"><i>&delta;</i></span></b>; only <span class="m"><i>G</i></span> and <span class="m"><i>R</i></span> are random, so no distributional assumption and no replica homogeneity, and heterogeneous data does not touch it.</p>
      <p class="note">Three finite-population identities for a uniform <span class="m"><i>A</i></span>, <span class="m">|<i>A</i>|=<i>k</i></span>, over a zero-sum population are the <i>whole</i> toolkit:<br>
      <span class="idn">(1)</span>&nbsp;<span class="m">&#120124;[&sum;<sub><i>A</i></sub><i>&delta;<sub>i</sub></i>] = 0</span>, &nbsp;
      <span class="idn">(2)</span>&nbsp;<span class="m">&#120124;[(&sum;<sub><i>A</i></sub><i>&delta;<sub>i</sub></i>)<sup>2</sup>] = <span class="frac"><u><i>k</i>(<i>m</i>&minus;<i>k</i>)</u><s><i>m</i>&minus;1</s></span><span class="frac"><u><i>S</i></u><s><i>m</i></s></span></span>, &nbsp;
      <span class="idn">(3)</span>&nbsp;<span class="m">&#120124;[&sum;<sub><i>A</i></sub><i>&delta;<sub>i</sub></i><sup>2</sup>] = <span class="frac"><u><i>k</i></u><s><i>m</i></s></span><i>S</i></span>. &nbsp; Every result below is two applications of <span class="idn">(1)</span>&ndash;<span class="idn">(3)</span>, one over <span class="m"><i>G</i></span> and one over <span class="m"><i>R</i></span>.</p>
    </div>
  </section>''')

add("thm1", r'''
  <section>
    <h2><i>5</i> Theorem 1 &middot; <span class="recv">receive</span> sets the contraction</h2>
    <div class="body">
      <div class="eq m lg" style="margin-top:1mm">
        <span class="frac"><u>&#120124;[<i>S</i>&prime;]</u><s><i>S</i></s></span> =
        (1 &minus; <span class="recv"><i>&phi;<sub>s</sub></i></span>) +
        <span class="frac"><u><i>&phi;<sub>s</sub></i>(1&minus;<i>&phi;<sub>s</sub></i>)</u><s><i>m</i>&minus;1</s></span>
        <span style="font-size:1.4em;vertical-align:-.16em">[</span>
        <span class="frac"><u>1&minus;<span class="send"><i>&phi;<sub>g</sub></i></span></u><s><span class="send"><i>&phi;<sub>g</sub></i></span></s></span> &minus; 1
        <span style="font-size:1.4em;vertical-align:-.16em">]</span>
      </div>
      <p>Over the whole model, <span class="m">&#120124;&#8214;&Delta;&prime;&#8214;<sup>2</sup> = (1&minus;<i>p&psi;</i>)&#8214;&Delta;&#8214;<sup>2</sup></span> with effective receive fraction <span class="m"><i>&psi;</i> = <span class="recv"><i>&phi;<sub>s</sub></i></span> + <i>O</i>(1/<i>m</i>)</span>.</p>
      <div class="key">
        <div class="t">Corollary 2 &middot; the surprise</div>
        <p><span class="m"><span class="recv"><i>&phi;<sub>s</sub></i></span> = 1 &nbsp;&rArr;&nbsp; &#120124;[<i>S</i>&prime;] = 0 &nbsp;for <b>any</b> <span class="send"><i>&phi;<sub>g</sub></i></span> &gt; 0.</span></p>
        <p style="margin-top:2.2mm">If every replica receives, the replicas agree <b>exactly</b>, even if only one contributed. Everyone adopting the <i>same</i> number is consensus, whatever that number is. <span class="send">Sending is not what the contraction needs.</span></p>
      </div>
      <p class="note">So the send path is absent from the consensus recursion to leading order, appearing only at <span class="m"><i>O</i>(1/<i>m</i>)</span>. What, then, does it cost?</p>
    </div>
  </section>''')

add("thm3", r'''
  <section>
    <h2><i>6</i> Theorem 3 &middot; <span class="send">send</span> moves the mean</h2>
    <div class="body">
      <p style="margin-top:0">It costs the value agreed upon. With <span class="m"><i>v</i> = <i>S</i>/<i>m</i></span>,</p>
      <div class="eq m lg">
        &#120124;[(<i>w&#772;</i>&prime;&minus;<i>w&#772;</i>)<sup>2</sup>] =
        <span class="frac"><u><i>v</i></u><s><i>m</i>&minus;1</s></span>
        <span style="font-size:1.4em;vertical-align:-.16em">[</span>
        <span class="send"><i>&phi;<sub>s</sub></i><sup>2</sup> <span class="frac"><u>1&minus;<i>&phi;<sub>g</sub></i></u><s><i>&phi;<sub>g</sub></i></s></span></span>
        + <span class="recv"><i>&phi;<sub>s</sub></i>(1&minus;<i>&phi;<sub>s</sub></i>)</span>
        <span style="font-size:1.4em;vertical-align:-.16em">]</span>
      </div>
      <p>The bracket holds both channels side by side. The <span class="send">send term diverges as <span class="m"><i>&phi;<sub>g</sub></i>&rarr;0</span></span> and vanishes at <span class="m"><i>&phi;<sub>g</sub></i>=1</span>; the <span class="recv">receive term peaks at <span class="m"><i>&phi;<sub>s</sub></i>=&frac12;</span></span> and vanishes at both ends. At full participation the mean is preserved exactly, as it must be.</p>
      <div class="key">
        <div class="t">Different rates, not just different terms</div>
        <p>Contraction is <span class="m"><i>O</i>(1)</span>. Displacement is <span class="m"><i>O</i>(1/<i>m</i>)</span>. <b>The two channels shrink at different rates as a deployment grows</b>, which is why the asymmetry is a design rule and not a curiosity.</p>
      </div>
    </div>
  </section>''')

add("proof", r'''
  <section>
    <h2><i>7</i> Both theorems, in four lines</h2>
    <div class="body">
      <p style="margin-top:0">Condition on <span class="m"><i>G</i></span>, so <span class="m"><i>b</i></span> is fixed. A replica in <span class="recv m"><i>R</i></span> ends at <span class="m"><i>w&#772;</i>+<i>b</i></span>, one outside keeps <span class="m"><i>w<sub>i</sub></i></span>, and the new mean is <span class="m"><i>w&#772;</i> + (|<i>R</i>|/<i>m</i>)<i>b</i> &minus; (1/<i>m</i>)&sum;<sub><i>R</i></sub><i>&delta;<sub>i</sub></i></span>. Expand <span class="m"><i>S</i>&prime;</span> and <span class="m">(<i>w&#772;</i>&prime;&minus;<i>w&#772;</i>)<sup>2</sup></span>, then take the expectation over <span class="m"><i>G</i></span> with <span class="idn">(1)</span> and <span class="idn">(2)</span>, and over <span class="m"><i>R</i></span> with <span class="idn">(2)</span> and <span class="idn">(3)</span>:</p>
      <div class="eq m sm">
        &#120124;<sub><i>G</i></sub>[<i>b</i>] = 0, &nbsp;&nbsp;
        &#120124;<sub><i>G</i></sub>[<i>b</i><sup>2</sup>] = <span class="frac"><u><i>S</i></u><s><i>m</i>(<i>m</i>&minus;1)</s></span>
        <span style="font-size:1.3em;vertical-align:-.14em">(</span><span class="frac"><u>1&minus;<i>&phi;<sub>g</sub></i></u><s><i>&phi;<sub>g</sub></i></s></span><span style="font-size:1.3em;vertical-align:-.14em">)</span>
      </div>
      <p class="note" style="margin-top:0">Both theorems take <span class="m"><i>&phi;<sub>g</sub></i></span> through that <i>single</i> second moment: in the contraction it is divided by <span class="m"><i>m</i>&minus;1</span>, in the displacement it is multiplied by <span class="m"><i>&phi;<sub>s</sub></i><sup>2</sup></span> and survives. <b>No inequality is used anywhere</b>, so neither statement can be an artefact of a loose bound.</p>
    </div>
  </section>''')

add("rho", r'''
  <section>
    <h2><i>7</i> Theorem 4 &middot; one knob between the two regimes</h2>
    <div class="body">
      <p style="margin-top:0">Independent failure and correlated failure are different theories, and deployments lie between. One parameter interpolates. With <span class="m"><i>c</i> = &#120124;|<i>G</i>&cap;<i>R</i>|/<i>m</i> &minus; <i>&phi;<sub>g</sub>&phi;<sub>s</sub></i></span> the <b>overlap excess</b> over independence, the bracket gains exactly one term, <span class="m">&minus;2(<i>&phi;<sub>s</sub></i>/<i>&phi;<sub>g</sub></i>)<i>c</i></span>. At equal rates <span class="m"><i>&phi;<sub>g</sub></i>=<i>&phi;<sub>s</sub></i>=<i>&phi;</i></span> the whole bracket collapses to one term, with <span class="m"><i>&rho;</i></span> the normalised overlap correlation:</p>
      <div class="eq m lg">
        &#120124;[(<i>w&#772;</i>&prime;&minus;<i>w&#772;</i>)<sup>2</sup>] =
        <span class="frac"><u>2<i>&phi;</i>(1&minus;<i>&phi;</i>)(1&minus;<i>&rho;</i>)</u><s><i>m</i>&minus;1</s></span><i>v</i>
      </div>
      <div class="key">
        <div class="t">&#961; is an architectural choice, not noise</div>
        <p><b>Correlation switches the send channel off completely</b> while moving the contraction by only <span class="m"><i>O</i>(1/<i>m</i>)</span>. A collective all-reduce is all-or-nothing, so <span class="m"><i>G</i>=<i>R</i></span>, <span class="m"><i>&rho;</i></span>=1, and the classical theory is exactly right. Pool- and aggregator-based sparse averaging with per-phase failure sits at <span class="m"><i>&rho;</i></span>&nbsp;&asymp;&nbsp;0, where it is exactly wrong.</p>
      </div>
    </div>
  </section>''')

add("cv", r'''
  <section>
    <h2><i>8</i> Theorem 5 &middot; <span class="m"><i>&phi;<sub>g</sub></i></span> is a dispersion, not a failure rate</h2>
    <div class="body">
      <p style="margin-top:0">Agora weights each sender by <b>the number of samples it processed since the last round</b>. A zero-weight sender, in their words, <i>absorbs but adds nothing</i>: that is <b>node 4 of panel 1</b>, created by the protocol rather than by a dropped packet. For <i>any</i> aggregation weights <span class="m"><i>u</i></span> summing to one, with every replica receiving,</p>
      <div class="eq m sm">
        &#120124;[(<i>w&#772;</i>&prime;&minus;<i>w&#772;</i>)<sup>2</sup>] =
        <span class="frac"><u><i>S</i> &sum;<sub><i>i</i></sub>(<i>u<sub>i</sub></i> &minus; 1/<i>m</i>)<sup>2</sup></u><s><i>m</i>&minus;1</s></span>
        &nbsp;=&nbsp; Theorem 3 at &nbsp;<i>&phi;<sub>g</sub></i> = <span class="frac"><u>1</u><s>1+<i>CV</i><sup>2</sup></s></span>
      </div>
      <p>Uniform sampling of <span class="m"><i>G</i></span> is the <i>special case</i>: its indicator weights satisfy <span class="m"><i>CV</i><sup>2</sup> = (1&minus;<i>&phi;<sub>g</sub></i>)/<i>&phi;<sub>g</sub></i></span> <b>exactly</b>, for every <span class="m"><i>m</i></span>. The send channel never cared about failure. It cares about <b>weight dispersion</b>, and failure is only one way to get it. Above <span class="m"><i>CV</i></span>=0.26, the <b>deliberate</b> weighting is a larger send perturbation than the accidental failures Agora monitors.</p>
      <div class="key">
        <div class="t">And it voids the reason send was cheap</div>
        <p>Theorem 3 is zero-mean <i>because</i> <span class="m"><i>G</i></span> is redrawn each round. Sample counts <b>persist</b>, and a node that processed more has also moved further, so the weights correlate with the deviations. At matched <span class="m"><i>CV</i></span>=0.5, fresh draws give mean 0 with rms growing as <span class="m">&radic;<i>T</i></span> (0.42 to 7.6 over <span class="m"><i>T</i></span>=10 to 3200); persistent weights give a mean growing <b>linearly</b> (2.2 to 705).</p>
      </div>
      <p>The same <span class="m"><i>CV</i></span> appears a third time as an algebraic identity, <span class="m">&sum;<i>u<sub>i</sub>s<sub>i</sub></i>/<i>s&#772;</i> = 1+<i>CV</i><sup>2</sup> = 1/<i>&phi;<sub>g</sub></i></span>: <b>the weighted consensus takes a step <span class="m">1/<i>&phi;<sub>g</sub></i></span> times the one the uniform mean takes</b>, which no learning-rate schedule sees.</p>
    </div>
  </section>''')

add("delta", r'''
  <section>
    <h2><i>9</i> Prop. 6 &middot; the remedy&rsquo;s own parameter is zero here</h2>
    <div class="body">
      <p style="margin-top:0">The remedy for non-doubly-stochastic mixing is <b>push-sum</b> (Kempe et al. 2003; Assran et al. 2019), which appears in no sparse-averaging system in this line. Its theory is priced by <b>one number</b>: <span class="m"><i>&delta;</i> &equiv; min<sub><i>i</i></sub> <i>&pi;<sub>i</sub></i></span>, the smallest entry of the stationary vector, <span class="m">= 1/<i>m</i></span> iff doubly stochastic. Consensus, stability and excess risk all carry <span class="m">1/<i>&delta;</i></span>, and the definition <b>requires <span class="m"><i>&pi;</i></span> unique and strictly positive</b>. Writing our operator as <span class="m"><i>M</i> = <i>D</i> + |<i>G</i>|<sup>&minus;1</sup><b>1</b><sub><i>R</i></sub><b>1</b><sub><i>G</i></sub><sup>&#8868;</sup></span>, its spectrum is exactly <span class="m">{1}<sup><i>m</i>&minus;|<i>R</i>|</sup> &cup; {<i>k</i>/|<i>G</i>|} &cup; {0}<sup>|<i>R</i>|&minus;1</sup></span>, <span class="m"><i>k</i>=|<i>G</i>&cap;<i>R</i>|</span>. So:</p>
      <table>
        <caption><b>Exhaustive</b> over all 4930 subset pairs at <span class="m"><i>m</i></span>=5,&thinsp;6.</caption>
        <thead><tr><th>the round</th><th>push-sum&rsquo;s precondition</th><th><span class="m"><i>&delta;</i></span></th></tr></thead>
        <tbody>
          <tr><td><span class="m"><i>&phi;<sub>g</sub></i></span>=<span class="m"><i>&phi;<sub>s</sub></i></span>=1</td><td>holds</td><td>1/<span class="m"><i>m</i></span></td></tr>
          <tr><td><span class="send">send</span> incomplete</td><td><span class="m"><i>&pi;</i></span> not strictly positive</td><td class="grow">0</td></tr>
          <tr><td><span class="recv">receive</span> incomplete</td><td><span class="m"><i>&pi;</i></span> not unique</td><td class="grow">0</td></tr>
        </tbody>
      </table>
      <p>The two channels break it in <b>two different ways</b>: a replica that never <b>contributes</b> is transient, so carries no stationary mass; one that never <b>receives</b> is absorbing, so the mass has nowhere unique to sit. The asymmetry reappears in the Perron structure, by a route independent of the proofs above. Push-sum the <i>algorithm</i> may still help; the analysis that licenses it does not transfer.</p>
    </div>
  </section>''')

add("tab", r'''
  <section>
    <h2><i>10</i> The operator behaves as derived</h2>
    <div class="body">
      <table style="margin-top:0">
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
      <p class="note">Row 2 is the whole poster in one line: at <span class="m"><span class="recv"><i>&phi;<sub>s</sub></i></span>=1</span> the retained disagreement is <b>0.00000</b> with half the replicas silent, while the mean shift is the largest in the table.</p>
    </div>
  </section>''')

add("tab2", r'''
  <section>
    <h2><i>10</i> Each refinement, checked on its own</h2>
    <div class="body">
      <table style="margin-top:0">
        <caption><b>Theorem 4</b>, by direct enumeration over controlled overlap. <span class="m"><i>m</i></span>=16, <span class="m"><i>&phi;<sub>g</sub></i>=<i>&phi;<sub>s</sub></i></span>=0.5, 1.2&times;10<sup>5</sup> draws per cell; displacement normalised by <span class="m"><i>v</i>/(<i>m</i>&minus;1)</span>.</caption>
        <thead><tr><th><span class="m"><i>&rho;</i></span></th><th>regime</th><th>meas.</th><th>formula</th><th><span class="m">&#120124;[<i>S</i>&prime;]/<i>S</i></span></th></tr></thead>
        <tbody>
          <tr><td class="m0">&minus;1</td><td>anti-correlated</td><td class="grow">1.00643</td><td>1.00000</td><td>0.46616</td></tr>
          <tr><td class="m0">0</td><td>independent &middot; Thm 3</td><td class="grow">0.49690</td><td>0.50000</td><td>0.50005</td></tr>
          <tr><td class="m0">+1</td><td><span class="m"><i>G</i>=<i>R</i></span> &middot; doubly stoch.</td><td class="zero">0.00000</td><td>0.00000</td><td>0.53343</td></tr>
        </tbody>
      </table>
      <table>
        <caption><b>Theorem 5</b>, matched to Agora at <span class="m"><i>m</i></span>=16. Their logged 15/16 reduce-success band fixes the failure-only row. Arbitrary-weight simulation agrees to <b>0.3%</b>; the step identity holds to machine precision.</caption>
        <thead><tr><th>source of the dispersion</th><th><span class="m"><i>CV</i></span></th><th><span class="m"><i>&phi;<sub>g</sub></i></span> eff.</th></tr></thead>
        <tbody>
          <tr><td>15/16 reduce-success band</td><td>0.258</td><td>0.9375</td></tr>
          <tr><td>sample counts, <span class="m"><i>CV</i></span>=0.40</td><td>0.400</td><td class="grow">0.8621</td></tr>
          <tr><td>sample counts, <span class="m"><i>CV</i></span>=0.50</td><td>0.500</td><td class="grow">0.8000</td></tr>
        </tbody>
      </table>
    </div>
  </section>''')

add("bud", r'''
  <section>
    <h2><i>11</i> A fixed budget, moved</h2>
    <div class="body">
      <figure style="margin-top:0">''' + FIG_BUD + r'''
        <figcaption>Total failure held at <b>25%</b>; only <i>which path absorbs it</i> varies. <span class="m"><i>m</i></span>=16, 3 seeds. Validation loss tracks the predicted contraction <span class="m"><i>&psi;</i></span> at all five splits while the predicted displacement moves the <b>opposite</b> way, 0.0125&rarr;0.0222. Each seed is monotone across all five splits; three independent five-point orderings agreeing by chance has probability &asymp;5&times;10<sup>&minus;6</sup>. <b>No reading of the <span class="m"><i>&phi;<sub>s</sub></i>=1</span> corner predicts this opposing motion.</b></figcaption>
      </figure>
    </div>
  </section>''')

add("eta", r'''
  <section>
    <h2><i>12</i> What it changes in the guarantee</h2>
    <div class="body">
      <p style="margin-top:0">Composing the contraction with a standard local-SGD recursion, for <span class="m"><i>L</i></span>-smooth objectives:</p>
      <div class="eq m">
        <i>&eta;</i> &lt; <span class="frac"><u><i>p</i> <span class="recv"><i>&phi;<sub>s</sub></i></span></u><s><i>c</i>(1 &minus; <i>p</i> <span class="recv"><i>&phi;<sub>s</sub></i></span>)<i>L</i></s></span>, &nbsp;&nbsp; <i>c</i> = 2 + <i>C</i>/2
      </div>
      <p><b>Effective sparsity is <span class="m"><i>p&phi;<sub>s</sub></i></span>, not <span class="m"><i>p</i></span>.</b> A run losing a quarter of its returns averages <b>3.75%</b> of coordinates, not 5%. The published form controls the <span class="m">2<i>&eta;L</i></span> term alone and leaves no room for <span class="m"><i>C&eta;</i><sup>2</sup><i>L</i><sup>2</sup></span>, so it is <b>not by itself sufficient</b>. Only the admissible range changes.</p>
      <p style="margin-top:2.8mm">A delay-corrected write puts <span class="m"><i>d<sub>i</sub></i> = <i>d&#772;</i> + <i>e<sub>i</sub></i></span> in place of the stale average, and the split says exactly where each piece lands:</p>
      <div class="eq m sm">
        <span class="frac"><u>&#120124;[<i>S</i>&prime;]</u><s><i>S</i></s></span> = <span class="recv"><span class="frac"><u>&#120124;&#8214;<i>e</i>&#8214;<sup>2</sup></u><s><i>S</i></s></span></span>, &nbsp;&nbsp;
        <i>w&#772;</i>&prime; &minus; <i>w&#772;</i> = <span class="send">(<i>w&#772;<sub>t&minus;&tau;</sub></i> + <i>d&#772;</i>) &minus; <i>w&#772;<sub>t</sub></i></span>
      </div>
      <p class="note">The corrector&rsquo;s cross-replica <span class="recv">spread</span> lands in the contraction channel, its <b>mean</b> in the displacement channel. Uncorrected averaging annihilates disagreement <b>exactly at every delay tested</b>; the residue is created by the corrector and grows monotonically with <span class="m">&Pi;</span>, 0.015 to 0.401 as <span class="m">&Pi;</span> goes 0.05 to 1. The tested EMA restores the mean to within 4% and <b>triples</b> the disagreement left standing. Correctors and receive-path reliability act on the same channel and <b>must be tuned jointly</b>.</p>
    </div>
  </section>''')

add("rule", r'''
  <section style="border-width:.9mm;border-color:var(--ink)">
    <h2 style="background:var(--ink);color:#fff;border-bottom-color:var(--ink)">The rule</h2>
    <div class="body rule">
      <ol>
        <li>Spend reliability budget on making replicas <span class="recv">receive</span> rather than <span class="send">send</span>.</li>
        <li>Carry <span class="m"><i>p&phi;<sub>s</sub></i></span> in guarantees, not <span class="m"><i>p</i></span>.</li>
        <li>Report a staleness corrector <i>with</i> the disagreement it buys back.</li>
        <li>If the send channel matters, couple the two failures: don&rsquo;t adopt what you didn&rsquo;t contribute to. For weighted aggregation, weight <i>gradients</i> by samples and average <i>parameters</i> uniformly.</li>
      </ol>
    </div>
  </section>''')

add("next", r'''
  <section>
    <h2><i>13</i> Where this goes next</h2>
    <div class="body">
      <ol class="num">
        <li><b>Re-plot existing deployment data against <span class="m"><i>&phi;<sub>s</sub></i></span> alone.</b> Agora&rsquo;s participation threshold is measured on a <i>merged</i> metric, while their injection study already separates gather from return. Splitting the axis tests Theorem 1 at <b>zero experimental cost</b>, and is the single most informative next step.</li>
        <li><b>Log the sample-count <span class="m"><i>CV</i></span>.</b> Theorem 5 turns one histogram into an effective <span class="m"><i>&phi;<sub>g</sub></i></span> and a consensus step multiplier. No system in this line reports it.</li>
        <li><b>A rate in both parameters.</b> The identities are one round and exact, and the step-size condition is only <i>sufficient</i>. A rate in <span class="m">(<i>p&phi;<sub>s</sub></i>, <i>&phi;<sub>g</sub></i>)</span> jointly needs the displacement recursion closed across rounds, which the same three identities support.</li>
        <li><b>Push-sum at <span class="m"><i>&delta;</i>=0</span>.</b> Proposition 6 removes the licence, not the algorithm. Open: whether a <span class="m"><i>&delta;</i></span> time-averaged over a window of rounds restores a usable bound.</li>
        <li><b>Designing <span class="m"><i>&rho;</i></span>.</b> It is set by the protocol, so there is a design problem: the cheapest coupling reaching a target <span class="m"><i>&rho;</i></span> without serialising the two phases.</li>
      </ol>
    </div>
  </section>''')

add("scope", r'''
  <section>
    <h2><i>&#9888;</i> What this does not claim</h2>
    <div class="body">
      <p style="font-size:5.3mm;line-height:1.45;color:var(--mute);margin-top:0">The step-size result is a <b>sufficient</b> condition: a step size tuned on nominal <span class="m"><i>p</i></span> exceeds it, which is a statement about the certificate, not a proof of instability. The identities are <b>one round</b>, exact for arbitrary fixed weights, not a convergence guarantee under heterogeneous objectives. The corrector trade-off is measured for the tested EMA and delays. The linear-in-<span class="m"><i>T</i></span> drift assumes weights that persist and correlate with deviations, and no deployment reports its weight <span class="m"><i>CV</i></span>, so those rows are illustrative. Training evidence is 45M parameters on WikiText-103, with replicas stepped sequentially in one process.</p>
    </div>
  </section>''')
