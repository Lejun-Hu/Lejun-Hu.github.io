/**
 * 主题切换
 * 在浅色和深色主题之间切换
 */
function toggleTheme() {
  const html = document.documentElement;
  const currentTheme = html.getAttribute('data-theme') || 'dark';
  const newTheme = currentTheme === 'light' ? 'dark' : 'light';

  html.setAttribute('data-theme', newTheme);
  localStorage.setItem('theme', newTheme);

  // 同步切换按钮图标
  syncThemeToggle();
}

/**
 * 同步主题切换按钮状态
 * 根据当前主题显示/隐藏对应的图标
 */
function syncThemeToggle() {
  const html = document.documentElement;
  const currentTheme = html.getAttribute('data-theme') || 'dark';
  const lightIcon = document.querySelector('.theme-icon-light');
  const darkIcon = document.querySelector('.theme-icon-dark');

  if (lightIcon && darkIcon) {
    if (currentTheme === 'dark') {
      lightIcon.style.display = 'none';
      darkIcon.style.display = 'inline';
    } else {
      lightIcon.style.display = 'inline';
      darkIcon.style.display = 'none';
    }
  }
}

/**
 * 移动端菜单切换
 * 点击汉堡按钮时显示/隐藏导航菜单
 */
function toggleMenu() {
  const nav = document.querySelector('.nav-links');
  const toggle = document.querySelector('.menu-toggle');

  nav.classList.toggle('active');
  toggle.classList.toggle('active');
}

/**
 * 滚动时头部阴影效果
 * 当页面滚动超过 50px 时，给头部添加阴影
 */
window.addEventListener('scroll', () => {
  const header = document.querySelector('.site-header');

  if (window.scrollY > 50) {
    header.style.boxShadow = '0 4px 6px -1px rgb(0 0 0 / 0.1)';
  } else {
    header.style.boxShadow = 'none';
  }
});

/**
 * 技术栈标签悬停效果
 * 为技术栈标签添加简单的交互反馈
 */
document.addEventListener('DOMContentLoaded', () => {
  const skillTags = document.querySelectorAll('.tech-skill-tag');

  skillTags.forEach(tag => {
    tag.addEventListener('mouseenter', () => {
      tag.style.transform = 'translateY(-1px)';
    });

    tag.addEventListener('mouseleave', () => {
      tag.style.transform = 'translateY(0)';
    });
  });

  // 同步主题切换按钮图标
  syncThemeToggle();
});

/**
 * 技术栈分类折叠/展开交互
 * 支持：1) 折叠宏（收起/展开整个技术栈网格）
 *       2) 单个分类折叠/展开
 *       3) 全局全部折叠/展开（控制每个分类的展开状态）
 */
document.addEventListener('DOMContentLoaded', () => {
  const grid = document.getElementById('tech-stack-grid');
  const macroToggle = document.getElementById('macro-toggle');
  const categories = document.querySelectorAll('.tech-category');
  const globalToggle = document.getElementById('toggle-all-categories');

  // 1. 折叠宏：收起/展开整个技术栈网格
  if (macroToggle && grid) {
    macroToggle.addEventListener('click', () => {
      const isExpanded = macroToggle.getAttribute('aria-expanded') === 'true';
      const newState = !isExpanded;

      macroToggle.setAttribute('aria-expanded', newState);
      const textSpan = macroToggle.querySelector('.toggle-text');
      if (textSpan) {
        textSpan.textContent = newState ? '收起一级目录' : '展开一级目录';
      }

      if (newState) {
        grid.classList.remove('collapsed-macro');
      } else {
        grid.classList.add('collapsed-macro');
      }
    });
  }

  // 2. 单个分类折叠/展开
  categories.forEach(category => {
    const header = category.querySelector('.tech-category-header');
    const toggleBtn = category.querySelector('.category-toggle-btn');

    if (!header || !toggleBtn) return;

    const toggleCategory = () => {
      const isCollapsed = category.classList.contains('collapsed');
      category.classList.toggle('collapsed');
      toggleBtn.setAttribute('aria-expanded', isCollapsed);
    };

    header.addEventListener('click', toggleCategory);
  });

  // 3. 全局折叠/展开按钮：控制每个分类的展开状态
  if (globalToggle) {
    globalToggle.addEventListener('click', () => {
      const isAllExpanded = globalToggle.getAttribute('aria-expanded') === 'true';
      const newState = !isAllExpanded;

      categories.forEach(category => {
        const toggleBtn = category.querySelector('.category-toggle-btn');
        if (newState) {
          category.classList.remove('collapsed');
        } else {
          category.classList.add('collapsed');
        }
        if (toggleBtn) {
          toggleBtn.setAttribute('aria-expanded', newState);
        }
      });

      globalToggle.setAttribute('aria-expanded', newState);
      const textSpan = globalToggle.querySelector('.toggle-text');
      const iconSpan = globalToggle.querySelector('.toggle-icon');
      if (textSpan) {
        textSpan.textContent = newState ? '收起全部二级目录' : '展开全部二级目录';
      }
      if (iconSpan) {
        iconSpan.textContent = newState ? '▼' : '▶';
      }
    });
  }
});

/**
 * 平滑滚动（为不支持 CSS scroll-behavior 的浏览器提供回退）
 * 当点击导航链接时，平滑滚动到对应区域
 */
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
  anchor.addEventListener('click', function (e) {
    e.preventDefault();
    const target = document.querySelector(this.getAttribute('href'));
    if (target) {
      target.scrollIntoView({
        behavior: 'smooth',
        block: 'start'
      });

      // 移动端点击后关闭菜单
      const nav = document.querySelector('.nav-links');
      const toggle = document.querySelector('.menu-toggle');
      nav.classList.remove('active');
      toggle.classList.remove('active');
    }
  });
});

/**
 * 项目展开/收起交互
 * 点击项目标题行时展开/收起详情面板
 */
document.addEventListener('DOMContentLoaded', () => {
  const projectRows = document.querySelectorAll('.project-row');

  projectRows.forEach(row => {
    const header = row.querySelector('.project-header');
    const toggleBtn = row.querySelector('.project-toggle');

    if (!header || !toggleBtn) return;

    const toggleProject = () => {
      const isExpanded = row.classList.contains('expanded');

      // 切换展开状态
      row.classList.toggle('expanded');
      toggleBtn.setAttribute('aria-expanded', !isExpanded);
    };

    header.addEventListener('click', toggleProject);
  });
});

// ============================================
// 笔记页面目录侧边栏 (TOC Sidebar)
// ============================================

/**
 * 生成并管理笔记页面的浮动目录
 * - 从文章内容的 h1, h2 标题提取目录
 * - 点击目录项平滑滚动到对应标题
 * - 滚动时高亮当前阅读的章节
 */
(function() {
  const tocList = document.getElementById('toc-list');
  const noteContent = document.getElementById('note-content');
  if (!tocList || !noteContent) return;

  // 提取 h1, h2, h3 标题，构建嵌套目录树
  const headings = noteContent.querySelectorAll('h1, h2, h3');
  if (headings.length === 0) {
    const sidebar = document.querySelector('.toc-sidebar');
    if (sidebar) sidebar.style.display = 'none';
    return;
  }

  const tocItems = [];
  let currentH2Li = null; // 跟踪当前 h2 的 li，用于嵌套 h3

  headings.forEach((heading, index) => {
    // 确保每个标题都有 id
    if (!heading.id) {
      heading.id = 'toc-heading-' + index;
    }

    const tagName = heading.tagName.toLowerCase(); // h1, h2, h3
    const text = heading.textContent.trim();
    const id = heading.id;

    const li = document.createElement('li');
    li.className = 'toc-item';

    const a = document.createElement('a');
    a.href = '#' + id;
    a.className = 'toc-link toc-link-' + tagName;
    a.textContent = text;
    a.dataset.target = id;
    // h3 长标题用 title 属性展示完整文字
    if (tagName === 'h3') {
      a.title = text;
    }

    // 点击平滑滚动
    a.addEventListener('click', function(e) {
      e.preventDefault();
      const target = document.getElementById(id);
      if (target) {
        const headerOffset = 80; // 留出顶部导航空间
        const elementPosition = target.getBoundingClientRect().top;
        const offsetPosition = elementPosition + window.pageYOffset - headerOffset;

        window.scrollTo({
          top: offsetPosition,
          behavior: 'smooth'
        });

        // 更新 URL hash（不触发默认跳转）
        history.pushState(null, null, '#' + id);
      }
    });

    if (tagName === 'h3' && currentH2Li) {
      // h3 嵌套在当前 h2 下方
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
      // h1 或 h2：直接加入主列表
      li.appendChild(a);
      tocList.appendChild(li);
      tocItems.push({ link: a, heading: heading });
      // h2 作为下一个 h3 序列的父节点
      if (tagName === 'h2') {
        currentH2Li = li;
      }
    }
  });

  // 滚动高亮当前章节（使用 IntersectionObserver）
  const observerOptions = {
    root: null,
    rootMargin: '-80px 0px -60% 0px',
    threshold: 0
  };

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        // 移除所有高亮
        tocItems.forEach(item => item.link.classList.remove('active'));
        // 高亮当前
        const activeItem = tocItems.find(item => item.heading === entry.target);
        if (activeItem) {
          activeItem.link.classList.add('active');
        }
      }
    });
  }, observerOptions);

  headings.forEach(heading => observer.observe(heading));

  // 页面加载时，如果 URL 有 hash，高亮对应目录项
  if (window.location.hash) {
    const hash = window.location.hash.slice(1);
    const activeItem = tocItems.find(item => item.heading.id === hash);
    if (activeItem) {
      activeItem.link.classList.add('active');
    }
  }
})();

// ============================================
// 面试难题集：分类筛选与关键词搜索
// ============================================

document.addEventListener('DOMContentLoaded', () => {
  const list = document.getElementById('qa-list');
  if (!list) return;

  const items = Array.from(list.querySelectorAll('.qa-item'));
  const chipsContainer = document.getElementById('qa-filter-chips');
  const searchInput = document.getElementById('qa-search');
  const emptyState = document.getElementById('qa-empty');

  let activeCategory = 'all';
  let keyword = '';

  // 根据卡片上的 data-category 动态生成分类筛选按钮
  if (chipsContainer) {
    const categories = [];
    items.forEach(item => {
      const category = item.dataset.category;
      if (category && !categories.includes(category)) {
        categories.push(category);
      }
    });

    categories.forEach(category => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'qa-chip';
      btn.dataset.filter = category;
      btn.textContent = category;
      chipsContainer.appendChild(btn);
    });

    chipsContainer.addEventListener('click', (e) => {
      const btn = e.target.closest('.qa-chip');
      if (!btn) return;

      activeCategory = btn.dataset.filter;
      chipsContainer.querySelectorAll('.qa-chip').forEach(chip => {
        chip.classList.toggle('active', chip === btn);
      });
      applyFilter();
    });
  }

  function applyFilter() {
    let visibleCount = 0;

    items.forEach(item => {
      const matchCategory = activeCategory === 'all' || item.dataset.category === activeCategory;
      const haystack = [
        item.dataset.title || '',
        item.dataset.tags || '',
        item.dataset.desc || ''
      ].join(' ').toLowerCase();
      const matchKeyword = !keyword || haystack.includes(keyword);

      const show = matchCategory && matchKeyword;
      item.hidden = !show;
      if (show) visibleCount++;
    });

    if (emptyState) {
      emptyState.hidden = visibleCount !== 0;
    }
  }

  if (searchInput) {
    searchInput.addEventListener('input', () => {
      keyword = searchInput.value.trim().toLowerCase();
      applyFilter();
    });
  }
});

// ============================================
// 技术视频：分类筛选、标签筛选与关键词搜索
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

  // 根据卡片上的 data-category 动态生成分类筛选按钮
  if (chipsContainer) {
    const categories = [];
    cards.forEach(card => {
      const category = card.dataset.category;
      if (category && !categories.includes(category)) {
        categories.push(category);
      }
    });

    categories.forEach(category => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'video-chip';
      btn.dataset.filter = category;
      btn.textContent = category;
      chipsContainer.appendChild(btn);
    });

    chipsContainer.addEventListener('click', (e) => {
      const btn = e.target.closest('.video-chip');
      if (!btn) return;

      activeCategory = btn.dataset.filter;
      chipsContainer.querySelectorAll('.video-chip').forEach(chip => {
        chip.classList.toggle('active', chip === btn);
      });
      applyFilter();
    });
  }

  // 点击卡片上的标签进行快速筛选（再次点击取消）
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
    let visibleCount = 0;

    cards.forEach(card => {
      const matchCategory = activeCategory === 'all' || card.dataset.category === activeCategory;
      const cardTags = (card.dataset.tags || '').split(',').map(t => t.trim()).filter(Boolean);
      const matchTag = !activeTag || cardTags.includes(activeTag);
      const haystack = [
        card.dataset.title || '',
        card.dataset.platform || '',
        card.dataset.category || '',
        card.dataset.tags || '',
        card.dataset.brief || ''
      ].join(' ').toLowerCase();
      const matchKeyword = !keyword || haystack.includes(keyword);

      const show = matchCategory && matchTag && matchKeyword;
      card.hidden = !show;
      if (show) visibleCount++;
    });

    if (emptyState) {
      emptyState.hidden = visibleCount !== 0;
    }
  }

  if (searchInput) {
    searchInput.addEventListener('input', () => {
      keyword = searchInput.value.trim().toLowerCase();
      applyFilter();
    });
  }
});
