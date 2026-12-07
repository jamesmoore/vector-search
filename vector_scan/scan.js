const jobs = document.querySelector("#scan-jobs");
const interval = 2500;

async function refreshJobs() {
  try {
    const response = await fetch("/scan/jobs");
    if (response.ok) {
      // Preserve any expanded error details while someone is reading them.
      if (!jobs.querySelector("details[open]")) {
        jobs.innerHTML = await response.text();
      }
    }
  } catch {
    // Retry on the next poll if the server is temporarily unavailable.
  } finally {
    if (jobs.querySelector("[data-active]")) {
      window.setTimeout(refreshJobs, interval);
    }
  }
}

if (jobs?.querySelector("[data-active]")) {
  window.setTimeout(refreshJobs, interval);
}
