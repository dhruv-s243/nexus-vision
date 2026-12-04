// Shared UI helpers for Nexus Vision
window.NexusUI = {
  showToast(message, type = 'info') {
    let container = document.getElementById('nvToastContainer');
    if (!container) {
      container = document.createElement('div');
      container.id = 'nvToastContainer';
      container.className = 'nv-toast-container';
      document.body.appendChild(container);
    }
    const toast = document.createElement('div');
    toast.className = `nv-toast ${type}`;
    const icon =
      type === 'error'
        ? 'fa-circle-exclamation text-danger'
        : type === 'success'
        ? 'fa-circle-check text-success'
        : 'fa-circle-info text-info';
    toast.innerHTML = `<div class="d-flex align-items-center gap-2"><i class="fa-solid ${icon}"></i><span></span></div>`;
    toast.querySelector('span').textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transition = 'opacity 0.25s ease';
      setTimeout(() => toast.remove(), 260);
    }, 3600);
  },

  escapeHtml(value) {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  },

  avatarSrc(path) {
    return path && path.trim() ? path : '/images/default_avatar.png';
  },
};
