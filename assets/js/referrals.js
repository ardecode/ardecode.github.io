// Only record the provider, never a referring URL, prompt or query string.
(() => {
  if (typeof window.gtag !== 'function') return;
  const sources = new Map([
    ['chatgpt.com','ChatGPT'], ['chat.openai.com','ChatGPT'], ['claude.ai','Claude'],
    ['perplexity.ai','Perplexity'], ['gemini.google.com','Gemini'],
    ['copilot.microsoft.com','Copilot'], ['grok.com','Grok'], ['chat.mistral.ai','Le Chat']
  ]);
  let host = '';
  try { host = new URL(document.referrer).hostname; } catch {}
  if (host === location.hostname) return;
  const source = (new URLSearchParams(location.search).get('utm_source') || '').toLowerCase();
  for (const [domain, name] of sources) {
    if (host === domain || host.endsWith('.'+domain) || source === domain) {
      window.gtag('event','ai_referral',{ai_provider:name});
      break;
    }
  }
})();
