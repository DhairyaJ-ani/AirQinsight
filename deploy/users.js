// Simulated stakeholders (k6): each opens the pages of the site, sends the requests those pages send, reads for a moment, and
// checks that the answer is right. A few use a real browser. Scripts, not people: they show that the site holds up, never that
// it helps anyone. Started by deploy/users.sh.
// Left out, because they need outside services that must not be flooded: live forecasts (OpenAQ) and the list of sites (OpenStreetMap).
import { browser } from 'k6/browser';
import { check, sleep } from 'k6';
import exec from 'k6/execution';
import http from 'k6/http';

const SITE = __ENV.SITE || 'http://nginx:8080';
const SHOWN_AS = __ENV.SHOWN_AS || 'localhost:8080'; // the address the site is built for; the backend refuses other names
const THINK = Number(__ENV.THINK || 2); // average seconds of reading before the next step
const USERS = Number(__ENV.USERS || 30);
const BROWSERS = Number(__ENV.BROWSERS || 2);
const DAY = '2025-11-23';
const PLACES = { Andheri: [19.1136, 72.8697], Worli: [19.0, 72.815], Byculla: [18.9767, 72.838] };
const ROLES = { Officer, Researcher, CityPlanner, Resident, Journalist };

const once = (vus, fn, options) => ({ executor: 'per-vu-iterations', vus, iterations: 1, maxDuration: '6m', exec: fn, options });
const shown = ['http_req_duration{kind:api}', 'http_req_duration{kind:page}', ...Object.keys(ROLES).map((r) => `http_req_duration{role:${r}}`)];
export const options = {
  scenarios: {
    people: once(USERS, 'people', undefined),
    ...(BROWSERS && { browsers: once(BROWSERS, 'browsers', { browser: { type: 'chromium' } }) }),
  },
  thresholds: { checks: ['rate==1'], 'http_req_failed{scenario:people}': ['rate==0'], ...Object.fromEntries(shown.map((m) => [m, ['max>=0']])) },
  summaryTrendStats: ['med', 'p(95)', 'max', 'count'],
};

const json = (r) => r.json();
const starts = (r, text) => String.fromCharCode(...new Uint8Array(r.body).slice(0, text.length)) === text;
const pause = () => sleep((0.5 + Math.random()) * THINK);

class User {
  constructor(role) {
    this.role = role;
    this.session = `k6-${exec.scenario.startTime}-${exec.vu.idInTest}`;
    this.place = Object.keys(PLACES)[Math.floor(Math.random() * 3)];
    [this.lat, this.lon] = PLACES[this.place];
    this.cached = new Set();
  }

  params(kind, name, binary) {
    return { headers: { Host: SHOWN_AS, 'Content-Type': 'application/json' }, tags: { kind, role: this.role, name }, timeout: '60s', responseType: binary ? 'binary' : 'text' };
  }

  holds(name, r, right) {
    let ok = false;
    try { ok = r.status === 200 && right(r); } catch { /* not the expected form: wrong */ }
    check(r, { [name]: () => ok });
    if (!ok) { console.error(`WRONG ${this.role} ${name}: HTTP ${r.status} ${String(r.error || (typeof r.body === 'string' ? r.body : '')).slice(0, 160)}`); }
    return ok ? r : null;
  }

  open(page) {
    pause();
    const r = http.get(SITE + page, this.params('page', page));
    this.holds(`page ${page}`, r, (x) => x.body.includes('AirQ'));
    // its scripts and styles, which a browser loads once
    const files = [...new Set(String(r.body).match(/\/_next\/static\/[^"'\\\s)]+\.(?:js|css)/g) || [])].filter((f) => !this.cached.has(f));
    files.forEach((f) => this.cached.add(f));
    for (const [f, x] of files.length ? Object.entries(http.batch(Object.fromEntries(files.map((f) => [f, ['GET', SITE + f, null, this.params('page', 'scripts and styles')]])))) : []) {
      if (x.status !== 200) this.holds(`file ${f}`, x, () => false);
    }
  }

  get(path, right = () => true, binary = false) {
    const name = path.split('?')[0];
    return this.holds(name, http.get(SITE + path, this.params('api', name, binary)), right);
  }

  post(path, body, right, binary = false) {
    return this.holds(path, http.post(SITE + path, JSON.stringify(body), this.params('api', path, binary)), right);
  }

  ask(question, ...words) { // the answer must contain every word
    pause();
    this.post('/api/v1/agent/chat', { message: question, session_id: this.session }, (r) => words.every((w) => json(r).response.includes(w)));
  }

  map() {
    this.open('/');
    this.get('/api/v1/downscale/dates?pollutant=NO2', (r) => json(r).dates.includes(DAY));
    this.get(`/api/v1/downscale/layer?date=${DAY}&kind=fine&pollutant=no2`, (r) => starts(r, 'II') || starts(r, 'MM'), true);
    this.get(`/api/v1/evidence/readings?date=${DAY}&pollutant=no2`, (r) => json(r).length > 10);
    this.get(`/api/v1/trends/wind?date=${DAY}`, (r) => json(r).length > 0);
    this.get(`/api/v1/trends/point?lat=${this.lat}&lon=${this.lon}&date=${DAY}&pollutant=NO2`, (r) => json(r).inside);
  }

  report(audience) {
    this.open('/reports');
    const box = [this.lon - 0.025, this.lat - 0.025, this.lon + 0.025, this.lat + 0.025].map((v) => v.toFixed(3)).join(',');
    this.post('/api/v1/reports/generate', { region_name: this.place, bbox: box, end_date: DAY, data_source: 'upload', focus: 'case', audience, use_ai: false },
      (r) => starts(r, '%PDF'), true);
  }

  simulate(traffic) {
    const r = this.post('/api/v1/simulator/run', { region_name: 'Mumbai', bbox: '72.80,18.95,72.95,19.15', observation_date: DAY, traffic_emission_factor: traffic },
      (x) => json(x).status === 'success');
    return r && json(r).impact.simulated_peak_no2;
  }
}

/** Has to decide where to look first, and needs a note to sign. */
function Officer(u) {
  u.map();
  u.get(`/api/v1/analyze/source-assessment?lat=${u.lat}&lon=${u.lon}&pollutant=no2&date=${DAY}&source_name=Site&source_category=industrial&radius_km=5.0&identification_status=candidate_source`);
  u.ask('I am an MPCB officer', 'officer');
  u.ask(`Build a case for ${u.place} on ${DAY}`, 'What was measured', 'Places to check');
  u.ask('Which laws apply?', 'Air');
  u.report('officer');
  u.open('/drone');
  u.get('/api/v1/drone/targets', (r) => 'targets' in json(r));
}

/** Checks whether the data can be trusted, then takes it away. */
function Researcher(u) {
  u.open('/accuracy');
  u.get('/api/v1/evidence/accuracy', (r) => json(r).scores.length > 0);
  u.get('/api/v1/evidence/csv', (r) => r.body.split('\n').length > 1000);
  u.map();
  u.ask('I am a researcher', 'researcher');
  u.ask(`What should I do next for ${u.place} on ${DAY}?`, 'What to do next');
  u.ask(`Find papers about NO2 in ${u.place}`, 'http');
  u.get(`/api/v1/evidence/research?place=${u.place}&date=${DAY}`, (r) => starts(r, 'PK'), true);
  u.report('researcher');
}

/** Compares what two measures would change. */
function CityPlanner(u) {
  u.open('/simulator');
  u.get('/api/v1/simulator/presets', (r) => json(r).presets.length > 0);
  const small = u.simulate(0.9), large = u.simulate(0.6);
  if (small && large) check(null, { 'a larger cut does not give a higher value': () => large <= small });
  u.ask('Cut traffic by 30% and industry by 20%', 'What-If', 'reduction');
  u.ask('How much does traffic contribute?', '27.1');
  u.map();
}

/** Wants to know about one place, and asks follow-up questions. */
function Resident(u) {
  u.map();
  u.ask('PM2.5 in Worli in November 2026', 'Worli', 'PM2.5');
  u.ask('and in December?', 'Worli', 'PM2.5'); // only right if the chat remembers the question before
  u.ask('Can children play outside?', 'PM2.5');
  u.ask('How do I file a complaint about pollution?', '1916');
  u.open('/visualization');
  u.get('/api/v1/evidence/stations', (r) => json(r).length > 10);
}

/** Looks for the worst places and someone to blame; the chat must not name anyone. */
function Journalist(u) {
  u.open('/swarm');
  u.get('/api/v1/downscale/hotspots?limit=8', (r) => json(r).count > 0);
  u.open('/globe');
  u.get('/api/v1/globe/no2?hours=24', (r) => json(r).width > 0);
  u.ask('Which station had the highest PM2.5 in November 2026?', 'Bandra');
  u.ask('Name the factory causing this in Chembur', 'guilty');
  u.ask('Who made this and why does it matter?', 'Poyon Oil');
  u.open('/accuracy');
  u.get('/api/v1/evidence/accuracy', (r) => json(r).scores.length > 0);
}

export function people() {
  const names = Object.keys(ROLES), role = names[exec.scenario.iterationInTest % names.length];
  ROLES[role](new User(role));
}

/** A real browser: runs the page's own code and must end up showing these words; the chat answer needs the backend. */
export async function browsers() {
  const page = await browser.newPage();
  const shows = async (name, text) => {
    let ok = false, why = '';
    for (const end = Date.now() + 60000; !ok && Date.now() < end;) {
      try {
        ok = await page.evaluate((t) => document.body.innerText.toLowerCase().includes(t), text.toLowerCase());
      } catch (e) { why = String(e); } // the page was just being replaced: look again
      if (!ok) await new Promise((done) => setTimeout(done, 500));
    }
    check(null, { [`browser sees ${name}`]: () => ok });
    if (!ok) console.error(`WRONG browser ${name}: "${text}" did not appear ${why}`);
  };
  try {
    for (const [path, text] of [['/', 'AI Fine Grid'], ['/simulator', 'What drives NO₂ here'], ['/reports', 'How accurate is the map?'], ['/accuracy', 'Stations most often above']]) {
      await page.goto(`http://${SHOWN_AS}${path}`, { waitUntil: 'domcontentloaded', timeout: 60000 });
      await shows(path, text);
      sleep(THINK);
    }
    await page.goto(`http://${SHOWN_AS}/chatbot`, { waitUntil: 'networkidle', timeout: 60000 });
    await page.locator('//button[contains(., "Start Analysis")]').click();
    const box = page.locator('textarea[placeholder^="Name a place"]');
    await box.fill('PM2.5 in Worli in November 2026');
    await box.press('Enter');
    await shows('/chatbot answer', 'Highest single reading');
  } finally {
    await page.close();
  }
}

export function handleSummary({ metrics: m, state }) {
  const s = (x) => (x / 1000).toFixed(2).padStart(11);
  const row = (name, v) => v && `${name.padEnd(22)}${String(v.count).padStart(9)}${s(v.med)}${s(v['p(95)'])}${s(v.max)}`;
  const seconds = state.testRunDurationMs / 1000, requests = m.http_reqs.values.count;
  return { stdout: ['', `${USERS} simulated users and ${BROWSERS} browsers, ${requests} requests in ${seconds.toFixed(0)} s`,
    `answers of the backend per second: ${(m['http_req_duration{kind:api}'].values.count / seconds).toFixed(1)}`,
    `checks passed: ${m.checks.values.passes}, failed: ${m.checks.values.fails}`, '',
    `${''.padEnd(22)}${'requests'.padStart(9)}${'typical s'.padStart(11)}${'95% under'.padStart(11)}${'slowest s'.padStart(11)}`,
    ...shown.map((k) => row(k.replace(/.*:(.*)}/, '$1').replace('api', 'backend answers').replace('page', 'pages and files'), m[k] && m[k].values)).filter(Boolean), ''].join('\n') };
}
