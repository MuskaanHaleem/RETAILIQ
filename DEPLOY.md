# IDEAS Retail V12 | Release checklist

Keep this archive private. It contains internal snapshot data. The release is for one VPS and one API instance. The Windows launcher is for local review only. No production credentials are included.

## 1. Check the Windows copy

1. Stop the previous local server. Keep your existing Streamlit project, reports, data and .env unchanged.
2. Extract the ZIP under C:\Projects\IDEAS_Retail_ML so IDEAS_Retail_V12 sits beside app, reports and data.
3. With Python 3.12 installed, double-click Start-V12.cmd. Open http://127.0.0.1:5173 and refresh with Ctrl+F5. This uses the original project database.
4. Double-click Reconcile-V12.cmd. Review comparison.txt. An unavailable saved run, traceback or mismatch blocks approval. Check the number of populated forecasts too. Equal blanks do not prove forecast coverage.
5. Compare Streamlit and React with the same family, dates, snapshot and saved run. For the 1–15 December 2026 report check store IDs, order, net units, supply, expected ST and actual ST. Check November separately. Other dates use valid stock and recorded net sales. For this chart, items with positive stock and no transaction count as zero sales when every selected date appears in the network export. The check cannot detect partial store feeds. Missing dates pause this chart. The 100-unit minimum is applied after aggregation. A blank list can be valid.
6. Independently compare demand with the Notebook 20 export on the same cutoff, store and SKU. The bundled comparison verifies calculation consistency using the same inputs, without validating that separate export. Forecast generation and scheduled source imports remain external jobs.

## 2. Prepare the VPS

Use a patched Linux host such as Ubuntu 24.04 LTS with Docker Engine, Compose v2 supporting --wait, Bash, curl, Python 3 and host Caddy. The Dockerfiles supply Python 3.12, Node 22 for the React build, and Nginx. Keep PostgreSQL on a private route. Allow HTTPS and HTTP for certificate provisioning. Restrict SSH to trusted administrators. Leave ports 5432, 5173, 8000 and 8080 closed to the internet. Point the public hostname to the VPS. Use a staging hostname first.

Transfer the application privately into /opt/ideas-v12. Omit demo, evidence, .state, .venv, node_modules and all existing .env files from server uploads. Keep only the source, configs, scripts, reference94.py and verify.py for the build. Use a private repository. Never serve the project root as a website.

Copy the original data and reports trees to /srv/ideas-source/data and /srv/ideas-source/reports. Preserve file names, letter case, manifests and checksums. Grant container UID 10001 read and directory traversal permission. Only these two trees are mounted read-only. The release expects the V94 metadata catalogues, November reporting snapshot, store ASP profiles, campaign product master and image mapping, plus the original directories below.

- reports/outcome_1/storewise_sell_through/runs with a complete dec15_adaptive run dated 2026-12-15
- reports/outcome_1/itemwise_sell_through/model_runs for national forecast explanations
- reports/campaign_seasonality/v70_runs including the historical and daily exports

The saved report logic is specific to November and December 2026. Later reporting periods require additional validated model exports and code support. Sales and inventory use raw.retail_sales. Grant a dedicated user CONNECT, USAGE on raw and SELECT on that relation and raw.product_images if present. The image catalogues can supply missing mappings. Use a database certificate matching DB_HOST. For a private CA, put the public CA certificate in data/db-ca.pem and specify /project/data/db-ca.pem as DB_SSLROOTCERT. Never copy a private key there.

## 3. Configure Microsoft and the release

In Microsoft Entra create a single-tenant Web application with redirect URI https://YOUR-HOST/api/auth/callback. Define user/group app roles Retail.Viewer and Retail.Admin, require assignment and assign the designated users. Keep the client secret in the server secret store or protected .env. Track expiration and rotate before expiry.

From /opt/ideas-v12 run the following once.

    umask 077
    cp -n .env.example .env
    nano .env

Set IDEAS_PROJECT_PATH=/srv/ideas-source, IDEAS_PUBLIC_ORIGIN to the HTTPS origin without a path, both Entra IDs as lowercase UUIDs, secret value, DB settings and verified TLS. Single-quote literal secrets in Compose .env. Keep this file out of Git. Use ops/Caddyfile as a template, substitute the hostname, and merge the site into the host Caddy configuration. Keep public access restricted during acceptance.

    bash ops/deploy.sh
    sudo caddy validate --config /etc/caddy/Caddyfile
    sudo systemctl reload caddy
    curl -fsS https://YOUR-HOST/api/health

The script builds candidate images, checks source access, session storage, Microsoft authority discovery, saved reports and campaign examples, and runs V94 comparisons before switching services. It also checks the loopback endpoint and anonymous access denial. Do not skip failed checks. Health alone only tests process availability. A single-host update can briefly interrupt service.

## 4. Acceptance and recovery

- Sign in through HTTPS as a viewer and an admin. Verify an unassigned account is denied. Verify the viewer cannot change settings. Check sign-out, session expiry, refresh and audit history.
- Test both workspaces, slide controls, sidebar scroll, product photos, filters, exports and store → design → item → store navigation. Check top and bottom order with ties, empty groups, missing stock and invalid dates. Validate campaigns and IST against original outputs. Check the stock snapshot date independently.
- Run a representative concurrent-user test before opening access. Monitor health, error rates, response time, RAM, disk, TLS, report age and database load. Keep logs private. Back up the source reports, database and ideas-retail_ideas-state volume securely before release. Test a restore in staging. The volume stores sessions, settings and audit records.
- GitHub Actions validates pushes and pull requests. Deployment is manual. Retain the prior release, configuration, report version and images. On a failed post-switch check, restrict access and rerun the prior approved release with the same Compose project name and compatible data. Restore backed-up state only if necessary. Never run compose down -v during rollback.
