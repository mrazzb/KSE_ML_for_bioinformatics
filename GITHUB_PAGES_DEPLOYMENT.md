# GitHub Pages deployment

The course website is a static site in `site/`. It does not require Node, Quarto or a server at runtime.

## One-time GitHub setup

1. Push the `site-deployment` branch to GitHub, including `.github/workflows/deploy-site.yml`.
2. Open the repository on GitHub and go to **Settings → Pages**.
3. Under **Build and deployment**, select **GitHub Actions** as the source.
4. Push to the `site-deployment` branch, or start **Deploy course site** manually from the **Actions** tab.
5. GitHub will show the published URL in the workflow summary and under **Settings → Pages**.

For this repository the expected project-site URL is usually:

`https://mrazzb.github.io/KSE_ML_for_bioinformatics/`

The exact URL should be taken from GitHub after the first successful deployment.

## Updating the site

Edit files under `site/` and push them to `site-deployment`. The workflow publishes the contents of `site/` automatically.

If lectures or notebooks change, regenerate the rendered materials locally with:

```powershell
cd C:\Users\user\Desktop\kse\practicals\kse-github
py -3 _render_all_course_materials.py
```

The renderer preserves editable PowerPoint and notebook downloads alongside the browser previews.

## Local preview

```powershell
cd C:\Users\user\Desktop\kse\practicals\kse-github
py -m http.server 8000 --directory site
```

Open `http://localhost:8000`.

## Deployment scope

The workflow uploads only `site/`. It does not publish the course virtual environment, datasets, trained models or other repository folders. The current leaderboard link remains an external HTTP link and is not embedded into the GitHub Pages site.
