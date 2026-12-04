import { apiFetch } from './api.js';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', href: '/index.html', icon: 'fa-gauge-high', section: 'Monitoring' },
  { id: 'cameras', label: 'Cameras', href: '/cameras.html', icon: 'fa-video', section: 'Monitoring' },
  { id: 'training', label: 'Training Hub', href: '/training_menu.html', icon: 'fa-brain', section: 'Identity' },
  { id: 'recognized', label: 'Recognized Persons', href: '/recognized_persons.html', icon: 'fa-user-check', section: 'Identity' },
  { id: 'unrecognized', label: 'Unrecognized Faces', href: '/unrecognized_persons.html', icon: 'fa-user-secret', section: 'Identity' },
  { id: 'attendance', label: 'Attendance', href: '/attendance.html', icon: 'fa-clipboard-user', section: 'Operations' },
  { id: 'reports', label: 'Reports', href: '/reports.html', icon: 'fa-file-lines', section: 'Operations' },
  { id: 'analytics', label: 'Analytics', href: '/analytics.html', icon: 'fa-chart-line', section: 'Insights' },
  { id: 'user_logs', label: 'User Logs', href: '/user_logs.html', icon: 'fa-clock-rotate-left', section: 'Insights' },
];

/**
 * Verifies authentication via /api/me, injects sidebar + topbar shell around #app-root,
 * and loads shared modals from /_modals.html.
 */
export async function initLayout(activePage, pageTitle) {
  let me;
  try {
    me = await apiFetch('/api/me');
  } catch {
    window.location.href = '/login.html';
    return null;
  }

  document.title = `${pageTitle} — Nexus Vision`;

  const existingContent = document.getElementById('pageContent');
  const contentHtml = existingContent ? existingContent.innerHTML : '';

  let navHtml = '';
  let currentSection = '';
  for (const item of NAV_ITEMS) {
    if (item.section !== currentSection) {
      currentSection = item.section;
      navHtml += `<div class="nv-nav-section">${currentSection}</div>`;
    }
    const activeCls = item.id === activePage ? 'active' : '';
    navHtml += `
      <a href="${item.href}" class="nv-nav-link ${activeCls}">
        <i class="fa-solid ${item.icon}"></i>
        <span>${item.label}</span>
      </a>`;
  }

  const shell = document.createElement('div');
  shell.className = 'nv-shell';
  shell.innerHTML = `
    <aside class="nv-sidebar" id="nvSidebar">
      <div class="nv-brand">
        <div class="nv-brand-icon"><i class="fa-solid fa-eye"></i></div>
        <div>
          <div class="nv-brand-title">Nexus Vision</div>
          <div class="nv-brand-sub">Face Monitoring</div>
        </div>
      </div>
      <nav class="nv-nav">${navHtml}</nav>
      <div class="nv-sidebar-footer">
        <div class="d-flex align-items-center justify-content-between px-2 py-1">
          <div class="d-flex align-items-center gap-2 text-truncate">
            <i class="fa-solid fa-circle-user text-info fs-5"></i>
            <span class="small fw-semibold text-truncate" id="nvUsername"></span>
          </div>
          <button class="btn btn-sm btn-outline-danger" id="nvLogoutBtn" title="Sign Out">
            <i class="fa-solid fa-right-from-bracket"></i>
          </button>
        </div>
      </div>
    </aside>
    <div class="nv-main">
      <header class="nv-topbar">
        <div class="d-flex align-items-center gap-3">
          <button class="btn btn-sm btn-outline-secondary d-lg-none" id="nvSidebarToggle" aria-label="Toggle navigation">
            <i class="fa-solid fa-bars"></i>
          </button>
          <div>
            <h1 class="h5 mb-0 fw-semibold">${pageTitle}</h1>
          </div>
        </div>
        <div class="d-flex align-items-center gap-3">
          <span class="badge rounded-pill badge-live px-3 py-2 d-none d-sm-inline-flex align-items-center gap-2">
            <span class="pulse-dot"></span> System Online
          </span>
          <span class="small text-secondary" id="nvClock"></span>
        </div>
      </header>
      <main class="nv-content" id="nvMainContent"></main>
    </div>
  `;

  if (existingContent) {
    const mainSlot = shell.querySelector('#nvMainContent');
    mainSlot.appendChild(existingContent);
  } else {
    shell.querySelector('#nvMainContent').innerHTML = contentHtml;
  }

  document.body.prepend(shell);
  document.getElementById('nvUsername').textContent = me.username;

  // Load shared modals fragment if not already present
  if (!document.getElementById('nvConfirmModal')) {
    try {
      const resp = await fetch('/_modals.html');
      if (resp.ok) {
        const frag = await resp.text();
        const wrap = document.createElement('div');
        wrap.innerHTML = frag;
        document.body.appendChild(wrap);
      }
    } catch {
      // Non-fatal if _modals.html is unavailable
    }
  }

  // Mobile sidebar toggle
  const sidebar = document.getElementById('nvSidebar');
  document.getElementById('nvSidebarToggle')?.addEventListener('click', () => {
    sidebar.classList.toggle('open');
  });

  // Logout button
  document.getElementById('nvLogoutBtn')?.addEventListener('click', async () => {
    try {
      await apiFetch('/logout', { method: 'POST', skipAuthRedirect: true });
    } finally {
      window.location.href = '/login.html';
    }
  });

  // Live topbar clock
  const clockEl = document.getElementById('nvClock');
  const updateClock = () => {
    if (clockEl) {
      clockEl.textContent = new Date().toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
    }
  };
  updateClock();
  setInterval(updateClock, 1000);

  return me;
}
