import { ChangeDetectionStrategy, Component } from '@angular/core';

const REPO = 'https://github.com/Kareemwafaa/Tessel';
const NOTEBOOK = 'notebooks/tessel_backend.ipynb';

export const LINKS = {
  repo: REPO,
  benchmark: `${REPO}/blob/main/docs/benchmark.md#results`,
  colab: `https://colab.research.google.com/github/Kareemwafaa/Tessel/blob/main/${NOTEBOOK}`,
  kaggle: `https://www.kaggle.com/kernels/welcome?src=${REPO}/blob/main/${NOTEBOOK}`,
  local: `${REPO}#run-it`,
};

/** Everything below the tool: how it works, the benchmark and where to run it. */
@Component({
  selector: 'app-page-sections',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <section class="how" id="how">
      <h2>What happens to your photo</h2>
      <ol>
        <li>
          <img src="studio/step-1.webp" alt="" width="720" height="720" loading="lazy" />
          <h3>It gets cut out</h3>
          <p>The background is removed, so only the object is left.</p>
        </li>
        <li>
          <img
            class="on-white"
            src="studio/step-2.webp"
            alt=""
            width="720"
            height="1080"
            loading="lazy"
          />
          <h3>Six more views are drawn</h3>
          <p>
            A diffusion model works out what the object looks like from the sides you didn’t
            photograph.
          </p>
        </li>
        <li>
          <img src="studio/step-3.webp" alt="" width="720" height="720" loading="lazy" />
          <h3>The views become a mesh</h3>
          <p>A second model finds the one surface that agrees with all six views.</p>
        </li>
        <li>
          <img src="studio/step-4.webp" alt="" width="720" height="720" loading="lazy" />
          <h3>Colour goes back on</h3>
          <p>
            The views are baked into a texture, matched to your photo’s colours, and it all goes in
            one GLB file.
          </p>
        </li>
      </ol>
    </section>

    <section class="run">
      <div>
        <h2>Two ways to build the mesh</h2>
        <p>
          Both were tested on 30 scanned objects. The score is roughly how much of the surface lands
          in the right place, out of 100.
        </p>
        <table>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col">Score</th>
              <th scope="col">Build time</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">InstantMesh, the default</th>
              <td>79</td>
              <td>3 seconds</td>
            </tr>
            <tr>
              <th scope="row">NeuS</th>
              <td>75</td>
              <td>3 min 52 s</td>
            </tr>
          </tbody>
        </table>
        <p class="fine">
          Drawing the six views adds about 51 seconds to either. Measured on a free Kaggle T4.
          <a [href]="links.benchmark" target="_blank" rel="noopener">Read the full benchmark</a>
        </p>
      </div>
      <div id="gpu">
        <h2>Bring your own GPU</h2>
        <p>
          Tessel is free and open source, and it runs on a graphics card you start yourself. The
          notebook takes 10 to 15 minutes the first time, then gives you a link to paste here.
        </p>
        <ul>
          <li>
            <a [href]="links.kaggle" target="_blank" rel="noopener">Run it on Kaggle</a
            ><span>Free</span>
          </li>
          <li>
            <a [href]="links.colab" target="_blank" rel="noopener">Run it on Google Colab</a
            ><span>Free</span>
          </li>
          <li>
            <a [href]="links.local" target="_blank" rel="noopener">Run it on your own computer</a
            ><span>NVIDIA, 12 GB or more</span>
          </li>
        </ul>
      </div>
    </section>
  `,
})
export class PageSections {
  protected readonly links = LINKS;
}
