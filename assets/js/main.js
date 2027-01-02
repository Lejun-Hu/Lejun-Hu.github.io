// ============================================
// 1. 主题切换 & 移动端菜单
// ============================================

function toggleTheme() {
  const html = document.documentElement;
  const currentTheme = html.getAttribute('data-theme') || 'dark';
  const newTheme = currentTheme === 'light' ? 'dark' : 'light';

  html.setAttribute('data-theme', newTheme);
  localStorage.setItem('theme', newTheme);
}

// 色调主题切换器（科技风 / 莫兰迪 / 暖书房 / 森氧林 / 暮玫松，跨页面持久化）
document.addEventListener('DOMContentLoaded', () => {
  const picker = document.getElementById('palette-picker');
  const trigger = document.getElementById('palette-trigger');
  const menu = document.getElementById('palette-menu');
  if (!picker || !trigger || !menu) return;

  const options = Array.from(menu.querySelectorAll('.palette-option'));

  function applyPalette(palette) {
    const valid = ['tech', 'morandi', 'amber', 'forest', 'rose'].includes(palette) ? palette : 'tech';
    document.documentElement.setAttribute('data-palette', valid);
    localStorage.setItem('palette', valid);

    options.forEach(opt => {
      const isCurrent = opt.dataset.palette === valid;
      opt.classList.toggle('active', isCurrent);
      opt.setAttribute('aria-checked', String(isCurrent));
    });
  }

  function closeMenu() {
    menu.hidden = true;
    trigger.setAttribute('aria-expanded', 'false');
  }

  function togglePaletteMenu(e) {
    e.stopPropagation();
    const willOpen = menu.hidden;
    menu.hidden = !willOpen;
    trigger.setAttribute('aria-expanded', String(willOpen));
  }

  // 初始化同步高亮状态
  applyPalette(localStorage.getItem('palette') || 'tech');

  trigger.addEventListener('click', togglePaletteMenu);

  options.forEach(opt => {
    opt.addEventListener('click', () => {
      applyPalette(opt.dataset.palette);
      closeMenu();
    });
  });

  document.addEventListener('click', (e) => {
    if (!picker.contains(e.target)) {
      closeMenu();
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeMenu();
  });
});

function toggleMenu() {
  const nav = document.getElementById('nav-links');
  const toggle = document.querySelector('.menu-toggle');
  if (!nav || !toggle) return;

  const isOpen = nav.classList.toggle('active');
  toggle.classList.toggle('active', isOpen);
  toggle.setAttribute('aria-expanded', String(isOpen));
}

// 点击站内锚点时自动关闭移动端菜单
document.addEventListener('DOMContentLoaded', () => {
  const nav = document.getElementById('nav-links');
  const toggle = document.querySelector('.menu-toggle');
  if (!nav || !toggle) return;

  nav.querySelectorAll('a').forEach(link => {
    link.addEventListener('click', () => {
      nav.classList.remove('active');
      toggle.classList.remove('active');
      toggle.setAttribute('aria-expanded', 'false');
    });
  });
});

// ============================================
// 2. 顶部细阅读进度条（笔记详情页）
// ============================================

(function () {
  const bar = document.getElementById('reading-progress');
  if (!bar) return;

  function updateProgress() {
    const scrollTop = window.scrollY || document.documentElement.scrollTop;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docHeight > 0 ? Math.min(100, Math.max(0, (scrollTop / docHeight) * 100)) : 0;
    bar.style.width = pct.toFixed(2) + '%';
  }

  window.addEventListener('scroll', updateProgress, { passive: true });
  window.addEventListener('resize', updateProgress, { passive: true });
  updateProgress();
})();

// ============================================
// 3. 长文排版增强：表格横向滚动包裹 & 代码块一键复制
// ============================================

document.addEventListener('DOMContentLoaded', () => {
  const contentAreas = document.querySelectorAll('.note-content');
  if (contentAreas.length === 0) return;

  const copyIconSvg =
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"></rect>' +
    '<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"></path>' +
    '</svg>';

  const checkIconSvg =
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<polyline points="20 6 9 17 4 12"></polyline>' +
    '</svg>';

  contentAreas.forEach(area => {
    // 3.1 为表格包裹横向滚动容器
    area.querySelectorAll('table').forEach(table => {
      if (table.parentElement && table.parentElement.classList.contains('table-scroll')) return;
      const wrapper = document.createElement('div');
      wrapper.className = 'table-scroll';
      table.parentNode.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    });

    // 3.2 为代码块增加语言栏与一键复制按钮
    area.querySelectorAll('pre').forEach(pre => {
      const code = pre.querySelector('code');
      if (!code) return;

      // 找到需要包裹的最外层容器（兼容 Rouge 的 .highlighter-rouge 结构）
      const container = pre.closest('.highlighter-rouge') || pre;
      if (container.parentElement && container.parentElement.classList.contains('code-block-wrap')) return;

      // 解析语言名称
      let lang = 'text';
      const classSources = [code.className, container.className].join(' ');
      const match = /language-([\w+-]+)/i.exec(classSources);
      if (match && match[1]) {
        lang = match[1].toLowerCase();
      }

      const wrap = document.createElement('div');
      wrap.className = 'code-block-wrap';

      const header = document.createElement('div');
      header.className = 'code-block-header';

      const langLabel = document.createElement('span');
      langLabel.className = 'code-block-lang';
      langLabel.textContent = lang === 'plaintext' ? 'text' : lang;

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'code-copy-btn';
      copyBtn.innerHTML = copyIconSvg + '<span>复制</span>';

      copyBtn.addEventListener('click', () => {
        const text = code.innerText || code.textContent || '';
        const markCopied = () => {
          copyBtn.classList.add('copied');
          copyBtn.innerHTML = checkIconSvg + '<span>已复制</span>';
          setTimeout(() => {
            copyBtn.classList.remove('copied');
            copyBtn.innerHTML = copyIconSvg + '<span>复制</span>';
          }, 1800);
        };

        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(markCopied).catch(() => {});
        } else {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          try {
            document.execCommand('copy');
            markCopied();
          } catch (e) {}
          document.body.removeChild(ta);
        }
      });

      header.appendChild(langLabel);
      header.appendChild(copyBtn);

      container.parentNode.insertBefore(wrap, container);
      wrap.appendChild(header);
      wrap.appendChild(container);
    });
  });
});

// ============================================
// 4. 笔记页面浮动目录侧边栏 (TOC Sidebar)
// ============================================

(function () {
  const tocList = document.getElementById('toc-list');
  const noteContent = document.getElementById('note-content');
  if (!tocList || !noteContent) return;

  const headings = noteContent.querySelectorAll('h1, h2, h3');
  if (headings.length === 0) {
    const sidebar = document.querySelector('.toc-sidebar');
    if (sidebar) sidebar.style.display = 'none';
    return;
  }

  const tocItems = [];
  let currentH2Li = null;

  headings.forEach((heading, index) => {
    if (!heading.id) {
      heading.id = 'toc-heading-' + index;
    }

    const tagName = heading.tagName.toLowerCase();
    const text = heading.textContent.trim();
    const id = heading.id;

    const li = document.createElement('li');
    li.className = 'toc-item';

    const a = document.createElement('a');
    a.href = '#' + id;
    a.className = 'toc-link toc-link-' + tagName;
    a.textContent = text;
    a.dataset.target = id;
    if (tagName === 'h3') {
      a.title = text;
    }

    a.addEventListener('click', function (e) {
      e.preventDefault();
      const target = document.getElementById(id);
      if (target) {
        const offsetPosition = target.getBoundingClientRect().top + window.pageYOffset - 80;
        window.scrollTo({ top: offsetPosition, behavior: 'smooth' });
        history.pushState(null, null, '#' + id);
      }
    });

    if (tagName === 'h3' && currentH2Li) {
      li.classList.add('toc-item-sub');
      let subList = currentH2Li.querySelector('.toc-sublist');
      if (!subList) {
        subList = document.createElement('ul');
        subList.className = 'toc-sublist';
        currentH2Li.appendChild(subList);
      }
      li.appendChild(a);
      subList.appendChild(li);
      tocItems.push({ link: a, heading: heading });
    } else {
      li.appendChild(a);
      tocList.appendChild(li);
      tocItems.push({ link: a, heading: heading });
      if (tagName === 'h2') {
        currentH2Li = li;
      }
    }
  });

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          tocItems.forEach(item => item.link.classList.remove('active'));
          const activeItem = tocItems.find(item => item.heading === entry.target);
          if (activeItem) activeItem.link.classList.add('active');
        }
      });
    },
    { root: null, rootMargin: '-80px 0px -65% 0px', threshold: 0 }
  );

  headings.forEach(heading => observer.observe(heading));

  if (window.location.hash) {
    const hash = window.location.hash.slice(1);
    const activeItem = tocItems.find(item => item.heading.id === hash);
    if (activeItem) activeItem.link.classList.add('active');
  }
})();

// ============================================
// 5. 通用列表筛选器（技术笔记 & 面试难题集）
// ============================================

function initSimpleFilter({ listId, itemSelector, chipsId, chipClass, searchId, emptyId }) {
  const list = document.getElementById(listId);
  if (!list) return;

  const items = Array.from(list.querySelectorAll(itemSelector));
  const chipsContainer = document.getElementById(chipsId);
  const searchInput = document.getElementById(searchId);
  const emptyState = document.getElementById(emptyId);

  let activeCategory = 'all';
  let keyword = '';

  if (chipsContainer) {
    const categories = [];
    items.forEach(item => {
      const cat = item.dataset.category;
      if (cat && !categories.includes(cat)) categories.push(cat);
    });

    categories.forEach(cat => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'filter-chip' + (chipClass ? ' ' + chipClass : '');
      btn.dataset.filter = cat;
      btn.textContent = cat;
      chipsContainer.appendChild(btn);
    });

    chipsContainer.addEventListener('click', (e) => {
      const btn = e.target.closest('.filter-chip');
      if (!btn) return;
      activeCategory = btn.dataset.filter;
      chipsContainer.querySelectorAll('.filter-chip').forEach(c => {
        c.classList.toggle('active', c === btn);
      });
      applyFilter();
    });
  }

  function applyFilter() {
    let visible = 0;
    items.forEach(item => {
      const matchCat = activeCategory === 'all' || item.dataset.category === activeCategory;
      const haystack = [
        item.dataset.title || '',
        item.dataset.category || '',
        item.dataset.tags || '',
        item.dataset.desc || ''
      ].join(' ').toLowerCase();
      const matchKw = !keyword || haystack.includes(keyword);
      const show = matchCat && matchKw;
      item.hidden = !show;
      if (show) visible++;
    });
    if (emptyState) emptyState.hidden = visible !== 0;
  }

  if (searchInput) {
    searchInput.addEventListener('input', () => {
      keyword = searchInput.value.trim().toLowerCase();
      applyFilter();
    });
  }
}

document.addEventListener('DOMContentLoaded', () => {
  initSimpleFilter({
    listId: 'notes-grid',
    itemSelector: '.note-card',
    chipsId: 'notes-filter-chips',
    chipClass: '',
    searchId: 'notes-search',
    emptyId: 'notes-empty'
  });

  initSimpleFilter({
    listId: 'qa-list',
    itemSelector: '.qa-item',
    chipsId: 'qa-filter-chips',
    chipClass: 'qa-chip',
    searchId: 'qa-search',
    emptyId: 'qa-empty'
  });
});

// ============================================
// 6. 技术视频：分类、标签联动筛选与搜索
// ============================================

document.addEventListener('DOMContentLoaded', () => {
  const list = document.getElementById('video-list');
  if (!list) return;

  const cards = Array.from(list.querySelectorAll('.video-card'));
  const chipsContainer = document.getElementById('video-filter-chips');
  const searchInput = document.getElementById('video-search');
  const emptyState = document.getElementById('video-empty');
  const tagResetBtn = document.getElementById('video-tag-reset');
  const activeTagLabel = document.getElementById('video-active-tag-label');

  let activeCategory = 'all';
  let activeTag = '';
  let keyword = '';

  if (chipsContainer) {
    const categories = [];
    cards.forEach(card => {
      const cat = card.dataset.category;
      if (cat && !categories.includes(cat)) categories.push(cat);
    });

    categories.forEach(cat => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'filter-chip video-chip';
      btn.dataset.filter = cat;
      btn.textContent = cat;
      chipsContainer.appendChild(btn);
    });

    chipsContainer.addEventListener('click', (e) => {
      const btn = e.target.closest('.filter-chip');
      if (!btn) return;
      activeCategory = btn.dataset.filter;
      chipsContainer.querySelectorAll('.filter-chip').forEach(c => {
        c.classList.toggle('active', c === btn);
      });
      applyFilter();
    });
  }

  list.addEventListener('click', (e) => {
    const tagBtn = e.target.closest('.video-tag-btn');
    if (!tagBtn) return;
    const clickedTag = tagBtn.dataset.tag || '';
    activeTag = activeTag === clickedTag ? '' : clickedTag;
    syncTagUI();
    applyFilter();
  });

  if (tagResetBtn) {
    tagResetBtn.addEventListener('click', () => {
      activeTag = '';
      syncTagUI();
      applyFilter();
    });
  }

  function syncTagUI() {
    list.querySelectorAll('.video-tag-btn').forEach(btn => {
      btn.classList.toggle('active', Boolean(activeTag) && btn.dataset.tag === activeTag);
    });
    if (tagResetBtn && activeTagLabel) {
      tagResetBtn.hidden = !activeTag;
      activeTagLabel.textContent = activeTag;
    }
  }

  function applyFilter() {
    let visible = 0;
    cards.forEach(card => {
      const matchCat = activeCategory === 'all' || card.dataset.category === activeCategory;
      const cardTags = (card.dataset.tags || '').split(',').map(t => t.trim()).filter(Boolean);
      const matchTag = !activeTag || cardTags.includes(activeTag);
      const haystack = [
        card.dataset.title || '',
        card.dataset.platform || '',
        card.dataset.category || '',
        card.dataset.tags || '',
        card.dataset.brief || ''
      ].join(' ').toLowerCase();
      const matchKw = !keyword || haystack.includes(keyword);
      const show = matchCat && matchTag && matchKw;
      card.hidden = !show;
      if (show) visible++;
    });
    if (emptyState) emptyState.hidden = visible !== 0;
  }

  if (searchInput) {
    searchInput.addEventListener('input', () => {
      keyword = searchInput.value.trim().toLowerCase();
      applyFilter();
    });
  }
});
