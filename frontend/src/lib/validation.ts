import { formatBytes } from "./format";

/** Client-side checks give instant feedback; the server remains the authority. Returns an error message or null. */
export function validateFile(file: File, maxMb: number): string | null {
  if (!file.name.toLowerCase().endsWith(".pdf")) return "Only PDF files are supported.";
  if (file.size === 0) return "The file is empty.";
  if (file.size > maxMb * 1024 * 1024) return `The file is ${formatBytes(file.size)}; the limit is ${maxMb} MB.`;
  return null;
}
