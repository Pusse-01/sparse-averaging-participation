from assets import QR_REPO, QR_SITE, FIG_SCH

TOP = r'''<header>
  <div>
    <h1>Which Half of Participation Does the <em>Sparse-Averaging Contraction</em> Need?</h1>
    <div class="byline">Nirodya Pussadeniya</div>
    <div class="affil">School of Information Technology, Deakin University, Australia</div>
    <div class="venue">NeurIPS 2026 &nbsp;&middot;&nbsp; CODEC-FM Workshop &nbsp;&middot;&nbsp; Poster</div>
  </div>
  <div class="qrs">
    <div class="qr">''' + QR_REPO + r'''<div><b>Code &amp; data</b>github.com/Pusse-01/<br>sparse-averaging-<br>participation</div></div>
    <div class="qr">''' + QR_SITE + r'''<div><b>Project page</b>nirodya.com</div></div>
  </div>
</header>

<div class="hook">
  <div>
    <div class="lab">The assumption, in one line</div>
    <p>Every sparse-averaging contraction proof writes this update for each selected coordinate <span class="m"><i>&mu;</i></span>. The left side carries the replica index. <b>The right side does not.</b></p>
    <p>So every replica is assumed both to <b>contribute</b> to the mean and to <b>adopt</b> it. In deployment these are two network events that fail independently, and are logged as separate counters in a permissionless 8.6B-parameter run.</p>
  </div>
  <div class="hookeq m">
    <i>w</i><sub class="idx"><i>i</i>:<i>&mu;</i></sub> &nbsp;&larr;&nbsp;
    <span class="frac"><u>1</u><s><i>m</i></s></span>
    &sum;<sub><i>j</i></sub> <i>w</i><sub class="non"><i>j</i>:<i>&mu;</i></sub>
    <small>index <span class="idx">i</span> on the left &nbsp;&middot;&nbsp; <span class="non">no i</span> on the right</small>
  </div>
  <div>
    <div class="lab">What we find</div>
    <p><b>Send failures are nearly free for agreement.</b> <span class="recv">Receive</span> failures reduce the contraction linearly; replicas agree <i>exactly</i> when every replica receives, however few contribute.</p>
    <p><b>Send failures charge elsewhere.</b> They displace the value agreed upon: a second channel that <b>doubly stochastic mixing cannot represent</b>, because it preserves the mean by construction.</p>
  </div>
</div>
'''

C1 = r'''
  <section>
    <h2><i>1</i><u><span class="q">Prior studies</span><span class="t2">One framework, and what it fixes in advance</span></u></h2>
    <div class="body">
      <p class="lede">Sparse parameter averaging is the communication primitive of the decentralized-training line: each round, replicas average a random <span class="m"><i>p</i></span>-fraction of coordinates (Beton et al., ICLR-W 2025), later deployed asynchronously (AsyncMesh, 2026) and permissionlessly at 8.6B parameters (Agora, 2026).</p>
      <p>Its guarantees come from <b>one framework</b>: model a round as multiplication by a mixing matrix <span class="m"><i>W</i></span> and bound disagreement through the spectral gap. Partial participation, dropout and staleness all enter as <i>weaker mixing</i>.</p>
      <div class="quote">
        <div class="m">Koloskova et al. (ICML 2020), Definition 1 requires <i>W</i> symmetric <b>and</b> doubly stochastic:<br>
        <span style="font-size:1.22em"><i>W</i><b>1</b> = <b>1</b> &nbsp;&nbsp;and&nbsp;&nbsp; <b>1</b><sup>&#8868;</sup><i>W</i> = <b>1</b><sup>&#8868;</sup></span></div>
        <cite>The first condition says every replica adopts an average. <b>The second <i>is</i> mean preservation.</b> Koloskova et al. themselves flag that requiring symmetry makes their setting less general than the directed / push-sum line (Kempe et al. 2003; Assran et al. 2019).</cite>
      </div>
      <p class="note">Non-mean-preserving consensus is classical (Fagnani &amp; Zampieri 2008) and we claim no novelty for the phenomenon. Nearest quantitative neighbour: federated learning over noisy channels finds <b>downlink noise more damaging than uplink</b> (Wei &amp; Shen 2021; Upadhyay &amp; Hashemi 2023), the channel-noise analogue of what we prove for <i>participation</i>. Soft-DSGD bounds mean displacement by disagreement, but assumes a symmetric failure matrix by channel reciprocity, which is exactly the assumption that erases the effect.</p>
    </div>
  </section>

  <section>
    <h2><i>2</i><u><span class="q">The problem</span><span class="t2">Participation is two events, not one</span></u></h2>
    <div class="body">
      <figure>
        ''' + FIG_SCH + r'''
        <figcaption>A round has a <span class="send">gather</span> phase and a <span class="recv">scatter</span> phase, and each can fail on its own. Theory assumes <b>neither</b> box occurs. Deployment logs them as separate counters: Agora records &ldquo;reduce success&rdquo; and &ldquo;averaging success&rdquo; independently.</figcaption>
      </figure>
      <div class="key">
        <div class="t">The question nobody asks</div>
        <p>Node 3 contributes but does not receive. Node 4 receives but does not contribute. <b>Do these two cost the same?</b> Every published guarantee answers &ldquo;yes&rdquo; by construction, because a single scalar <span class="m"><i>&phi;</i></span> stands for both.</p>
      </div>
    </div>
  </section>

  <section>
    <h2><i>3</i><u><span class="q">Motivation</span><span class="t2">The answer is not unknown, it is inexpressible</span></u></h2>
    <div class="body">
      <p class="lede">Separate the two phases and the round stops being doubly stochastic. Columns of non-contributing replicas sum below one.</p>
      <p>So within the dominant framework the send channel is not merely unstudied: <b>it is zero by assumption, and no contraction factor can express it.</b> Tightening a spectral gap cannot recover a quantity the model has set to zero.</p>
      <p>That is worth fixing for three reasons, all of them practical.</p>
      <ul>
        <li><b>Reliability is bought, not given.</b> Operators choose where to spend retries, replication and timeouts. If the two phases cost differently, the budget has a correct split and nobody knows it.</li>
        <li><b>The guarantee's own constant is wrong.</b> Effective sparsity is <span class="m"><i>p&phi;<sub>s</sub></i></span>, not <span class="m"><i>p</i></span>, so a step size certified at nominal <span class="m"><i>p</i></span> is outside its admissible range.</li>
        <li><b>Correctors are tuned blind.</b> Staleness correctors are evaluated on loss, which cannot separate a corrector that restores the mean from one that restores agreement.</li>
      </ul>
    </div>
  </section>
'''
