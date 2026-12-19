# Hosting Quantfolio

## Public demo

1. Merge the reviewed branch into main after CI passes. Connect the repository to [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
2. Choose main, set the entry point to **demo.py** and select Python 3.12. Leave secrets empty. Never deploy app.py as the public entry point.
3. Deploy and open the URL in a private window. Confirm the synthetic notice, Demo selected, no key field until Twelve Data is selected, seven tabs and a watermarked PDF. Only then add the verified URL to the README.
4. To disable hosted key entry, set QUANTFOLIO_PUBLIC_BYOK to the string 0, restart and verify in a fresh session. Revert the merged PR through GitHub if needed.

## Private analysis

Run `python -m streamlit run app.py --server.address 127.0.0.1` on your own machine. Choose Twelve Data and enter your personal key in the password field. No key belongs in Git, a URL, a screenshot, or a shared secret. Yahoo Finance remains available here with its own local database.

Each distinct symbol, including a separate benchmark, uses one daily time-series request. The app asks for USD prices in the United States with adjustment for splits and dividends. Periods approximate trading windows using 21, 63, 126, 252, 504, 1,260 or 2,520 observations. Availability depends on your plan and instrument. Check the last observation before interpreting results.

The session limits attempts to eight in a rolling minute and 800 per UTC day. These counters cannot track other tabs, apps or account activity. The provider enforces actual limits. If interrupted, wait and click **Load remaining symbols**. Completed symbols stay in memory for the current period. A refresh discards them. Editing weights or risk settings does not make another request. A failed request never selects a different provider automatically.

The Python server receives the key and sends it in the HTTPS Authorization header. Application code does not write private prices or keys to disk, log them, or place them in shared calculation caches. Disconnect or switch source to remove private session state. Anonymous counters remain. Closing a tab may leave session memory on the server until expiry. Downloads are user-controlled copies. Charts send derived series to the browser. Restrict access to generated files and do not assume that hiding a download button prevents reconstruction.

## Hosted access

The public entry point starts in Demo. Visitors can select Twelve Data and supply their own key. Yahoo Finance is unavailable here. Never configure a shared key. The server receives each key in memory. Confirm that your hosting and use comply with the applicable [provider terms](https://twelvedata.com/terms) and any conditions of your permission.

Leave QUANTFOLIO_PUBLIC_BYOK unset to enable personal keys by default. To temporarily disable this option, set the following root-level entry in Streamlit Secrets and restart the app.

```toml
QUANTFOLIO_PUBLIC_BYOK = "0"
```

Remove that entry or set it to the string "1" and restart to enable the option again. Check two independent browser sessions. Disconnecting one must leave the other unaffected.
