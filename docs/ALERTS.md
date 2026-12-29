# Alert messages

A collision is 1 to 3 seconds away, so a phone message can't prevent it. Each step has its own job:

```
Critical alert
  ↓ at once
Floor siren                  warns the people in danger (simulated on screen)
  ↓ within a second or two
Supervisor's phone           floor map + "I'm on it" button
  ↓ no answer in 2 minutes
Manager's phone
  ↓ every day at 18:00
Summary to the manager       incidents, answers, response time
```

## Set up Telegram (about 5 minutes)

1. On your phone, open Telegram and write to **@BotFather**: `/newbot`. Choose a name.
2. BotFather sends a key. Put it in `.env`, and treat it like a password:
   ```
   TELEGRAM_BOT_TOKEN=<the key>
   ```
3. Find your chat id. The command shows a link; open it on your phone and press **Start**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 telegram
   ```
4. Put the number it prints in `.env`:
   ```
   TELEGRAM_SUPERVISOR_CHAT_ID=<the number>
   ```
   For a second person, repeat step 3 on their phone and use `TELEGRAM_MANAGER_CHAT_ID`. Without it,
   the manager's messages go to the supervisor's chat, which is fine for a demo.
5. Start again, so the new values are used:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 up
   ```
6. Open <http://localhost:8088>, choose "Near miss (simulated)" and press **Play**.

Without these values everything still works; messages are only logged, and the dashboard says so.

## Rules

- Only **critical** alerts are sent. Warnings stay on the dashboard.
- One message per incident: the forecast and the rule alert about the same two people count as one,
  and it is not repeated within 5 minutes.
- The first answer wins, from the phone or from the dashboard. The messages then show who it was.
- Not delivered? It is tried again for 10 minutes, also after a restart. The manager is told after 2
  minutes even if the supervisor could not be reached.
- Alerts older than 30 seconds (the service was off) are not sent.
- Simulated scenarios are marked "TEST" and are not counted in the summary.

The times are in [`configs/notify.yaml`](../configs/notify.yaml).

## Privacy and security

- The picture is **drawn from positions**. No camera picture leaves the PC.
- Telegram receives the alert text, the drawn map and the camera name.
- Answers are accepted only from the supervisor's and the manager's chat.
- The key is in `.env` only. It never appears in logs or error messages.

## Limits

- The siren is simulated. A real one needs hardware on the floor and its own safety check.
- Telegram fits a demo. A company would use its own channel, such as Teams or SMS: a new class in
  `notify/channels.py`.
- Run one notifier. Two at the same time could send a message twice.
- The dashboard has no login, so an answer given there is saved as "Dashboard", without a name.
- If the service is off at 18:00, that day's summary is skipped. `scripts\demo.ps1 summary` sends it.
