# Validation of the TypeScript / Python rebuild

## Passed

- TypeScript strict compilation and Vite production build.
- Four meaningful Python test groups passed (`4 passed`).
- Registration and login with hashed passwords, logout/session invalidation.
- Anonymous scan/history access denied; CSRF checks and foreign-origin checks.
- Two-account isolation; deleting one account's history does not affect another.
- Invalid image and out-of-range detection threshold rejected.
- Real CPU checkpoint inference through the authenticated scan API.
- All 29 checkpoint labels match the 29 catalogue entries in exact ID order.
- All 29 detail API routes and production SPA routes served successfully.
- Every class has description, signs, treatment/care and prevention content;
  all 18 disease/pest pages have primary university extension source links.
- Seven controlled same-class detections produce one grouped result with a
  count; treatment/prevention and circle annotations are present.
- Selected-crop mismatch produces an uncertain result without relabelling.
- SHA-256 verification: original project files and checkpoint unchanged.
- All 12 cropped PDF examples processed through real logged-in API scans.
  `validation_samples.json` records those outputs without retaining photos.
- Primary text/background contrast pairs calculated at 6.24:1 or higher,
  exceeding the 4.5:1 target for ordinary text in both modes.
- Installed Python packages passed pip dependency checks.

## What this does not establish

The PDF photos cover 10 distinct reference classes. PDF captions are not verified
plant diagnoses. The original model's bell-pepper and grape false-healthy results
remain in the new API. This is a website rebuild, not model retraining.

No public host was configured or deployed. No real browser-camera hardware,
mobile-browser visual QA, or Windows installation was executed here. The frontend
was verified by compilation/build and server-route tests, not a browser screenshot.
The API test environment was Python 3.12 on Linux with CPU-only PyTorch.
Healthy/affected grouping and mismatch unit checks used a controlled detector;
real model checks and PDF sample inference were separate.

Account login is installation-local. Password reset, email verification, and
third-party SSO are not implemented. SQLite requires persistent hosting storage.
Photos are processed in memory; scan records persist in account-specific history.
Basic non-leaf screening and circles remain visual estimates with documented
false-acceptance/false-rejection possibilities.
