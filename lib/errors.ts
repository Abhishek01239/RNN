/** An error whose message is written for the user. Anything else is reported as a generic failure. */
export class AppError extends Error {
  constructor(public status: number, message: string, public code = "error", public fields?: Record<string, string>) {
    super(message);
  }
}
