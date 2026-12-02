interface BackendLineProps {
  /** The analysis backend answered the health check. */
  ok: boolean;
  /** The store's last backend error, if any. */
  error: string | null;
}

/**
 * The one line a backend panel prints about the backend.
 *
 * While the backend is unreachable the panel says so once, quietly. The
 * masthead status, the notice above §I and the "needs first" line under the
 * section title already carry the news; each panel used to add two more lines
 * in red, so a visitor who arrived while the free Space was asleep, which is
 * most first visits, scrolled past the same error seven times.
 *
 * Once the backend is up, an error is a request this panel's section made and
 * had refused, and it is shown in full.
 */
export default function BackendLine({ ok, error }: BackendLineProps) {
  if (!ok) {
    return (
      <p className="mb-6 font-serif text-sm italic text-slate-500">
        waiting for the analysis backend
      </p>
    );
  }
  if (error) {
    return (
      <p
        role="alert"
        className="mb-6 font-serif text-sm italic text-vermillion-light"
      >
        {error}
      </p>
    );
  }
  return null;
}
