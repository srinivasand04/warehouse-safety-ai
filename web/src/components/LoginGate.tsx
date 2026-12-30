import { type FormEvent, type ReactNode, useCallback, useEffect, useState } from "react";
import { api, ApiError, LOGIN_NEEDED } from "../api";

type State = "checking" | "open" | "login" | "offline";
const RETRY_MS = 3000;

/** Shows the dashboard only after login, if DASHBOARD_PASSWORD is set in .env. */
export function LoginGate({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>("checking");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const check = useCallback(() => {
    api
      .session()
      .then((s) => setState(s.logged_in ? "open" : "login"))
      .catch(() => setState((s) => (s === "open" ? s : "offline")));
  }, []);
  useEffect(check, [check]);
  useEffect(() => {
    if (state !== "offline") return;
    const t = setInterval(check, RETRY_MS);
    return () => clearInterval(t);
  }, [state, check]);
  useEffect(() => {
    const again = () => setState("login"); // the session ended
    window.addEventListener(LOGIN_NEEDED, again);
    return () => window.removeEventListener(LOGIN_NEEDED, again);
  }, []);

  if (state === "open") return children;
  if (state !== "login") {
    return (
      <p className="empty" role="status">
        {state === "offline" ? "The API does not answer. Trying again…" : "Loading…"}
      </p>
    );
  }
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api.login(password);
      setPassword("");
      setState("open");
    } catch (err) {
      const status = err instanceof ApiError ? err.status : 0;
      setError(
        status === 401
          ? "Wrong password."
          : status === 429
            ? "Too many attempts. Wait a minute."
            : "The API does not answer.",
      );
    } finally {
      setBusy(false);
    }
  };
  return (
    <form className="login panel" onSubmit={(e) => void submit(e)}>
      <h1>Warehouse SafetyAI</h1>
      <label>
        Password
        <input
          type="password"
          autoComplete="current-password"
          autoFocus
          required
          value={password}
          onChange={(e) => setPassword(e.target.value)}
        />
      </label>
      <button className="play-btn" disabled={busy}>
        Log in
      </button>
      {error && (
        <p role="alert" className="text-critical">
          {error}
        </p>
      )}
    </form>
  );
}
