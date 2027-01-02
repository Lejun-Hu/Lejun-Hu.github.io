// ============================================
// 1. 主题切换、色调切换 & 移动端菜单（含互斥与状态栏同步）
// ============================================

const THEME_BAR_COLORS = {
  tech: { dark: '#080a0f', light: '#ffffff' },
  morandi: { dark: '#131518', light: '#f6f4ef' },
  amber: { dark: '#0f0d0b', light: '#fcf9f3' },
  forest: { dark: '#0d1412', light: '#f4f7f4' },
  rose: { dark: '#14121d', light: '#faf5f2' }
};

function syncThemeColorMeta() {
  const meta = document.getElementById('meta-theme-color');
  if (!meta) return;
  const html = document.documentElement;
  const theme = html.getAttribute('data-theme') || 'dark';
  const palette = html.getAttribute('data-palette') || 'tech';
  const set = THEME_BAR_COLORS[palette] || THEME_BAR_COLORS.tech;
  meta.setAttribute('content', set[theme] || set.dark);
}

function closeMobileNav() {
  const nav = document.getElementById('nav-links');
  const toggle = document.querySelector('.menu-toggle');
  if (nav) nav.classList.remove('active');
  if (toggle) {
    toggle.classList.remove('active');
    toggle.setAttribute('aria-expanded', 'false');
  }
}

function closePaletteMenu() {
  const menu = document.getElementById('palette-menu');
  const trigger = document.getElementById('palette-trigger');
  if (menu) menu.hidden = true;
  if (trigger) trigger.setAttribute('aria-expanded', 'false');
}

function toggleTheme() {
  const html = document.documentElement;
  const currentTheme = html.getAttribute('data-theme') || 'dark';
  const newTheme = currentTheme === 'light' ? 'dark' : 'light';

  html.setAttribute('data-theme', newTheme);
  try {
    localStorage.setItem('theme', newTheme);
  } catch (e) {}
  syncThemeColorMeta();
}

// 色调主题切换器（科技风 / 莫兰迪 / 暖书房 / 森氧林 / 暮玫松，跨页面持久化）
document.addEventListener('DOMContentLoaded', () => {
  const picker = document.getElementById('palette-picker');
  const trigger = document.getElementById('palette-trigger');
  const menu = document.getElementById('palette-menu');
  if (!picker || !trigger || !menu) return;

  const options = Array.from(menu.querySelectorAll('.palette-option'));

  function applyPalette(palette, persist = true) {
    const valid = ['tech', 'morandi', 'amber', 'forest', 'rose'].includes(palette) ? palette : 'tech';
    document.documentElement.setAttribute('data-palette', valid);
    if (persist) {
      try {
        localStorage.setItem('palette', valid);
      } catch (e) {}
    }
    syncThemeColorMeta();

    options.forEach(opt => {
      const isCurrent = opt.dataset.palette === valid;
      opt.classList.toggle('active', isCurrent);
      opt.setAttribute('aria-checked', String(isCurrent));
    });
  }

  function togglePaletteMenu(e) {
    e.stopPropagation();
    const willOpen = menu.hidden;
    if (willOpen) closeMobileNav();
    menu.hidden = !willOpen;
    trigger.setAttribute('aria-expanded', String(willOpen));
  }

  // 初始化同步高亮状态（优先读取首屏防闪烁脚本已选定的 data-palette）
  let initialPalette = document.documentElement.getAttribute('data-palette');
  if (!initialPalette) {
    try {
      initialPalette = localStorage.getItem('palette');
    } catch (e) {}
  }
  applyPalette(initialPalette || 'tech', false);

  trigger.addEventListener('click', togglePaletteMenu);

  options.forEach(opt => {
    opt.addEventListener('click', () => {
      applyPalette(opt.dataset.palette);
      closePaletteMenu();
    });
  });

  document.addEventListener('click', (e) => {
    if (!picker.contains(e.target)) {
      closePaletteMenu();
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closePaletteMenu();
      closeMobileNav();
    }
  });
});

function toggleMenu() {
  const nav = document.getElementById('nav-links');
  const toggle = document.querySelector('.menu-toggle');
  if (!nav || !toggle) return;

  const isOpen = nav.classList.toggle('active');
  if (isOpen) closePaletteMenu();
  toggle.classList.toggle('active', isOpen);
  toggle.setAttribute('aria-expanded', String(isOpen));
}

// 点击站内锚点或页面空白处时自动关闭移动端菜单
document.addEventListener('DOMContentLoaded', () => {
  const nav = document.getElementById('nav-links');
  const toggle = document.querySelector('.menu-toggle');
  if (!nav || !toggle) return;

  nav.querySelectorAll('a').forEach(link => {
    link.addEventListener('click', closeMobileNav);
  });

  document.addEventListener('click', (e) => {
    if (nav.classList.contains('active') && !nav.contains(e.target) && !toggle.contains(e.target)) {
      closeMobileNav();
    }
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
// 4. 笔记页面目录系统（桌面侧边栏 + 移动端底部滑出抽屉 + 回顶）
// ============================================

(function () {
  const tocList = document.getElementById('toc-list');
  const mobileTocList = document.getElementById('mobile-toc-list');
  const noteContent = document.getElementById('note-content');
  const mobileFab = document.getElementById('mobile-note-fab');
  const mobileOpenBtn = document.getElementById('mobile-toc-open');
  const mobileCloseBtn = document.getElementById('mobile-toc-close');
  const mobileDrawer = document.getElementById('mobile-toc-drawer');
  const mobileBackdrop = document.getElementById('mobile-toc-backdrop');
  const backTopBtn = document.getElementById('mobile-back-top');

  if (!tocList || !noteContent) return;

  // 移动端回顶按钮随滚动显隐
  if (backTopBtn) {
    const syncBackTop = () => {
      backTopBtn.hidden = (window.scrollY || document.documentElement.scrollTop) < 360;
    };
    window.addEventListener('scroll', syncBackTop, { passive: true });
    syncBackTop();
    backTopBtn.addEventListener('click', () => {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  function closeMobileDrawer() {
    if (!mobileDrawer || !mobileBackdrop) return;
    mobileDrawer.classList.remove('open');
    mobileDrawer.setAttribute('aria-hidden', 'true');
    mobileBackdrop.hidden = true;
    document.body.classList.remove('drawer-open');
    if (mobileOpenBtn) mobileOpenBtn.setAttribute('aria-expanded', 'false');
  }

  function openMobileDrawer() {
    if (!mobileDrawer || !mobileBackdrop) return;
    closeMobileNav();
    closePaletteMenu();
    mobileBackdrop.hidden = false;
    mobileDrawer.classList.add('open');
    mobileDrawer.setAttribute('aria-hidden', 'false');
    document.body.classList.add('drawer-open');
    if (mobileOpenBtn) mobileOpenBtn.setAttribute('aria-expanded', 'true');

    // 将当前高亮章节滚动到抽屉可视区域
    const activeLink = mobileDrawer.querySelector('.toc-link.active');
    if (activeLink && activeLink.scrollIntoView) {
      activeLink.scrollIntoView({ block: 'center', behavior: 'instant' });
    }
  }

  if (mobileOpenBtn) mobileOpenBtn.addEventListener('click', openMobileDrawer);
  if (mobileCloseBtn) mobileCloseBtn.addEventListener('click', closeMobileDrawer);
  if (mobileBackdrop) mobileBackdrop.addEventListener('click', closeMobileDrawer);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeMobileDrawer();
  });

  const headings = noteContent.querySelectorAll('h1, h2, h3');
  if (headings.length === 0) {
    const sidebar = document.querySelector('.toc-sidebar');
    if (sidebar) sidebar.style.display = 'none';
    if (mobileOpenBtn) mobileOpenBtn.hidden = true;
    if (mobileFab && (!backTopBtn || backTopBtn.hidden)) {
      // 无目录时仍保留回顶功能
    }
    return;
  }

  const tocGroups = [];

  function buildTocInto(targetUl, closeOnClick) {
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
        if (closeOnClick) closeMobileDrawer();
        const target = document.getElementById(id);
        if (target) {
          const offsetPosition = target.getBoundingClientRect().top + window.pageYOffset - 76;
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
      } else {
        li.appendChild(a);
        targetUl.appendChild(li);
        if (tagName === 'h2') {
          currentH2Li = li;
        }
      }

      if (!tocGroups[index]) {
        tocGroups[index] = { heading: heading, links: [] };
      }
      tocGroups[index].links.push(a);
    });
  }

  buildTocInto(tocList, false);
  if (mobileTocList) buildTocInto(mobileTocList, true);

  function setActiveHeading(targetHeading) {
    tocGroups.forEach(group => {
      const isMatch = group.heading === targetHeading;
      group.links.forEach(link => link.classList.toggle('active', isMatch));
    });
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          setActiveHeading(entry.target);
        }
      });
    },
    { root: null, rootMargin: '-80px 0px -65% 0px', threshold: 0 }
  );

  headings.forEach(heading => observer.observe(heading));

  if (window.location.hash) {
    const hash = window.location.hash.slice(1);
    const activeGroup = tocGroups.find(group => group.heading.id === hash);
    if (activeGroup) setActiveHeading(activeGroup.heading);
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
