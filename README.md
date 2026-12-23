# LungCare AI

Upload a chest X-ray and get a pneumonia screening result, a heatmap, a written report and
nearby hospitals, and chat anonymously with a real doctor about the result.
Educational decision-support tool. Not a medical diagnosis.

## Run it in VS Code (Windows)
1. Open this folder in VS Code (File > Open Folder). Install the **Python** extension if VS Code asks.
2. First time only: Terminal > Run Task > **First-time setup (create .venv and install packages)**.
   This takes a few minutes.
3. Run and Debug (Ctrl+Shift+D) > **Run LungCare AI** > press the green arrow (or F5). When the models are
   loaded the browser opens by itself. The terminal also shows the links:
   - users: http://127.0.0.1:7860
   - doctors: http://127.0.0.1:7860/doctor
4. The first time, press **Doctor account** on the first page (under App Guide) and create the first doctor
   account. It is an admin and can add the other doctors under **Doctor accounts**.

If port 7860 is busy (for example an older copy is still running), the app uses the next free port and
prints the new link. Stop the app with the red square in VS Code or Ctrl+C in the terminal.

Without VS Code:
```
python -m venv .venv
.venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py
```

## Test it on your phone
The app keeps running on your computer. The phone only opens it over your home Wi-Fi, like a website
that only your home can see. Nobody outside your Wi-Fi can reach it.

1. The phone and the computer must be on the **same Wi-Fi**.
2. In VS Code: Run and Debug (Ctrl+Shift+D) > **Run LungCare AI for phone testing** > green arrow (F5).
3. The terminal prints a phone link such as `http://192.168.1.23:7860`. Type it into the phone's browser
   (Chrome or Safari) exactly, starting with `http://`.
4. The first time, Windows may ask whether Python can use the network. Tick **Private networks** and press **Allow**.
5. Optional: in the phone's browser choose **Add to Home Screen** to get a LungCare icon.

On the phone, **Choose X-ray** can take a photo or pick one from the gallery. The **use my location** button
in Hospitals does not work on a phone over this kind of link (phones only allow it on https sites), so type a
place name instead. On the computer it works as before.

If the phone cannot open the link:
- Check the phone is on the home Wi-Fi, not mobile data, and not on a "guest" Wi-Fi.
- On Windows: Settings > Network & internet > Wi-Fi > your network > set **Network profile type** to **Private**.
- If you pressed Cancel on the firewall question: Windows Security > Firewall & network protection >
  **Allow an app through firewall** > Change settings > find **Python** and tick **Private**. Then run it again.
- The address can change from day to day, so use the one the terminal prints each time.

## Use it
1. Add an X-ray (button, or drop it on the viewer). Name, age and sex are optional.
2. Press **Check X-ray**. You see Pneumonia (red) or Normal (green) with a confidence figure, and under it the
   **AI Screening Report**: findings, recommended next steps and warning signs, ready to download. Switch the
   picture between X-ray and Heatmap. (The lungs are still found
   in the background to focus the check and name lung zones, but the outline is not shown. If only one
   lung is found, the other is estimated as its mirror image across the spine. The heatmap colours are kept on
   the lungs and a little past their edges.) The **Home** button goes back to the first page.
   If the app cannot find the lungs (for example a poor-quality picture), it gives no result and offers
   to send the X-ray to a doctor in **Ask a doctor** instead.
3. Open **Hospitals** to search around a place.
4. Open **Ask a doctor** (or press **Ask a real doctor about this** under a result) to chat with a real doctor.
   No name is needed. The user can choose to share the latest result (report and X-ray). The browser remembers
   the chat, and the chat code opens it on another device.

## Doctor chat
- There is no public sign-up. The first doctor account (an admin) is made on the doctors' page, and only on
  the computer running the app, while no account exists yet. After that, admins add and disable doctors under
  **Doctor accounts**; other doctors can only answer chats.
- The same from a terminal: `python manage_doctors.py add | list | password USER | disable USER | enable USER`
  (also in VS Code: Run and Debug > **Add a doctor account**). Use `password USER` if someone forgets theirs.
- Doctors sign in at `/doctor`, see chats waiting for a reply first, answer, and close chats. A user writing
  again reopens a closed chat. New messages appear within a few seconds.
- Everything is kept in `data/lungcare.db` (SQLite, built into Python). Passwords are stored as salted hashes,
  and chat codes and sign-in tokens only as hashes. After 5 wrong passwords a username is locked for 5 minutes.

## Test performance
Measures prediction (accuracy, sensitivity, specificity, precision, F1, AUC, ROC), the heatmap (stays inside
the chest, names lung zones, stays quiet on normal X-rays), the lung outline (lungs found; Dice and IoU when
hand-drawn masks are given) and the time per X-ray. Every picture goes through exactly the same steps as the app.

In VS Code: Run and Debug > **Performance test** (or the quick one, 50 X-rays per class), then type the test
folder, for example `C:\data\chest_xray\test` (it needs NORMAL and PNEUMONIA sub-folders).
```
python evaluate.py C:\data\chest_xray\test
python evaluate.py C:\data\chest_xray\test --masks C:\data\lung_masks     (adds Dice / IoU)
```
The report opens in the browser and is saved with `metrics.json` and `predictions.csv` in `results/`.

`pytest` (or Terminal > Run Task > Run tests) runs the code tests.

## Train
Run `notebooks/01_train_classifier.ipynb` in Google Colab with a T4 GPU (training and evaluation).
`notebooks/02_train_unet.ipynb` trains the lung outline model. Put the files they make in `models/`:
`pneumonia_model.keras`, `threshold.json`, `classifier_test_metrics.json`, `unet_lungs.keras`.

## Folders
```
LungCare/
├─ app.py                 web server: start the app here
├─ manage_doctors.py      add and manage doctor accounts
├─ evaluate.py            performance test
├─ requirements.txt
├─ lungcare/              the analysis and the chat
│  ├─ pipeline.py         the analysis, step by step
│  ├─ classifier.py       pneumonia score (MobileNetV2)
│  ├─ gradcam.py          Grad-CAM heatmap
│  ├─ segmentation.py     lung outline (U-Net)
│  ├─ localize.py         lung zones and picture overlays
│  ├─ report.py, advice.py  report text and advice
│  ├─ hospitals.py        hospital search (OpenStreetMap)
│  ├─ chat.py, chat_routes.py  doctor chat: storage, accounts and API
│  └─ config.py           all settings
├─ static/                the web pages (index.html for users, doctor.html for doctors)
├─ models/                trained models and their test results
├─ notebooks/             training notebooks (Colab)
├─ tests/                 pytest tests
├─ data/                  chat database (made on first run)
└─ results/               performance test reports (made by evaluate.py)
```

## API
| Request | Returns |
|---|---|
| `POST /api/analyze` (file, name, age, sex, force) | result, images, report, or `rejected` |
| `GET /api/metrics` | test results from training |
| `GET /api/geocode?q=` | coordinates of a place |
| `GET /api/hospitals?lat=&lon=&radius_km=` | hospitals, nearest first |
| `POST /api/chat/start` | a new anonymous chat code |
| `GET /api/chat/messages?after=`, `POST /api/chat/send`, `POST /api/chat/share` | the user's chat (code in the `X-Chat-Code` header) |
| `POST /api/doctor/login`, `/logout`, `GET /api/doctor/me` | doctor sign-in |
| `GET`, `POST /api/doctor/setup` | the first (admin) account, from this computer only |
| `GET`, `POST /api/doctor/accounts`, `POST /api/doctor/accounts/{username}/active` | doctor accounts (admins) |
| `GET /api/doctor/chats`, `GET /api/doctor/chats/{id}/messages`, `POST .../reply`, `POST .../close` | doctors' chat desk |

## Not included
No encryption (HTTPS) or hosting. It is meant to run on your own computer. To let doctors and users reach it
over the internet, put it behind HTTPS first.
