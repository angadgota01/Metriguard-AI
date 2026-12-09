import { useEffect, useState } from "react";

/** Persisted "include demonstration data" preference shared across pages. */
export function useIncludeDemo(): [boolean, (v: boolean) => void] {
  const [value, setValue] = useState(() => localStorage.getItem("mg.includeDemo") !== "false");
  useEffect(() => {
    localStorage.setItem("mg.includeDemo", String(value));
  }, [value]);
  return [value, setValue];
}
