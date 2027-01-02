---
layout: default
title: 首页
description: Egan 的个人主页与 AI Infra 技术博客：聚焦大模型集合通信（NCCL / DeepEP）、RDMA 与在网计算、GPU 互联架构及推理框架。
---

{% assign published_notes = site.notes | where: "published", true | sort: "date" | reverse %}
{% assign featured_notes = published_notes | slice: 0, 3 %}
{% assign video_list = site.data.videos.items | sort: "date" | reverse %}
{% assign latest_video = video_list.first %}

<!-- ===== 首屏 Hero：极简极客工程师名片 ===== -->
<section id="about" class="hero-section grid-bg">
  <div class="container home-container hero-home-container">
    <div class="site-updated-bar">
      <time class="site-updated-text" datetime="{{ site.time | date_to_xmlschema }}" title="站点最近构建更新时间（北京时间 UTC+8）">
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <circle cx="12" cy="12" r="10"></circle>
          <polyline points="12 6 12 12 16 14"></polyline>
        </svg>
        <span>Last updated {{ site.time | date: "%Y-%m-%d %H:%M" }} UTC+8</span>
      </time>
    </div>

    <div class="hero-card">
      <div class="hero-top">
        <div class="hero-avatar-wrap">
          <img
            src="{{ '/assets/images/profile.jpg' | relative_url }}"
            alt="{{ site.author.name }}"
            class="hero-avatar"
            loading="eager">
        </div>

        <div class="hero-identity">
          <div class="hero-kicker">
            <span class="status-dot" aria-hidden="true"></span>
            <span>AI INFRA · COLLECTIVE COMMUNICATION</span>
          </div>
          <h1 class="hero-name">{{ site.author.name }}</h1>
          <p class="hero-role">
            Software Engineer with 1.5+ years of industry experience in collective communication for custom AI accelerators.
          </p>
        </div>
      </div>

      <!-- 英文技术方向与个人简介（完整保留原有英文介绍，结构化排版） -->
      <div class="hero-en-box">
        <p class="hero-en-lead">Currently expanding expertise across the full AI infra stack:</p>
        <ul class="hero-en-list">
          <li>Device-side MoE communication kernel function on ASIC</li>
          <li>RDMA/verbs, in-network compute (SHARP), and scale-up/scale-out interconnect (NVLink, UALink, InfiniBand)</li>
          <li>NCCL-level transport and collective communication</li>
          <li>Accelerator architecture (GPGPU &amp; DSA)</li>
          <li>LLM training and inference frameworks (vLLM &amp; SGLang)</li>
        </ul>
        <p class="hero-en-closing">
          Passionate about bridging the gap between software stack and AI hardware accelerator.
        </p>
      </div>

      <p class="hero-bio">
        通信工程 → 计算机与嵌入式工程 → AI Infra。长期关注集合通信以及全栈 AI 算力芯片软硬件架构，希望让算力在各类创新 AI 硬件上得到更充分的释放。这里持续记录我的源码精读笔记、技术视频与工程思考，希望能展示经历与思考的同时，找到潜在的合作伙伴。
      </p>

      <div class="hero-actions-row">
        <a href="{{ '/notes/' | relative_url }}" class="btn btn-primary">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"></path>
          </svg>
          <span>阅读技术笔记</span>
          <span class="btn-arrow" aria-hidden="true">→</span>
        </a>
        <a href="{{ '/videos/' | relative_url }}" class="btn btn-secondary">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <polygon points="6 3 20 12 6 21 6 3"></polygon>
          </svg>
          <span>技术视频</span>
        </a>
        <a href="{{ '/qa/' | relative_url }}" class="btn btn-secondary">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="10"></circle>
            <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"></path>
            <path d="M12 17h.01"></path>
          </svg>
          <span>面试难题集</span>
        </a>
        <a href="#contact" class="btn btn-ghost">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <rect width="20" height="16" x="2" y="4" rx="2"></rect>
            <path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"></path>
          </svg>
          <span>联系我</span>
        </a>
      </div>
    </div>
  </div>
</section>

<!-- ===== 精选技术输出：深度笔记 + 最新视频 ===== -->
<section class="section home-showcase">
  <div class="container home-container">
    <div class="section-head">
      <div>
        <span class="section-kicker">01 / SELECTED WRITING &amp; VIDEOS</span>
        <h2 class="section-heading">精选技术输出</h2>
      </div>
      <a href="{{ '/notes/' | relative_url }}" class="section-more">
        <span>全部 {{ published_notes | size }} 篇笔记</span>
        <span aria-hidden="true">→</span>
      </a>
    </div>

    <div class="featured-notes-grid">
      {% for note in featured_notes %}
      <article class="surface-card featured-note-card">
        <a href="{{ note.url | relative_url }}" class="card-cover-link">
          <div class="card-meta-row">
            {% if note.category %}
            <span class="meta-badge">{{ note.category }}</span>
            {% endif %}
            <span class="meta-date">{{ note.date | date: "%Y-%m-%d" }}</span>
          </div>
          <h3 class="featured-note-title">{{ note.title }}</h3>
          {% if note.description %}
          <p class="featured-note-desc">{{ note.description }}</p>
          {% endif %}
          <div class="featured-note-foot">
            {% if note.tags %}
            <div class="card-tags-mini">
              {% for tag in note.tags limit: 3 %}
              <span class="tag-subtle">{{ tag }}</span>
              {% endfor %}
            </div>
            {% endif %}
            <span class="card-arrow" aria-hidden="true">→</span>
          </div>
        </a>
      </article>
      {% endfor %}
    </div>

    {% if latest_video %}
    <div class="featured-video-banner surface-card">
      <div class="featured-video-left">
        <div class="featured-video-icon" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
            <polygon points="7 4 20 12 7 20 7 4"></polygon>
          </svg>
        </div>
        <div class="featured-video-body">
          <div class="card-meta-row">
            <span class="meta-badge meta-badge-video">最新视频</span>
            {% if latest_video.platform %}
            <span class="video-platform video-platform-{{ latest_video.platform | downcase }}">{{ latest_video.platform }}</span>
            {% endif %}
            {% if latest_video.date %}
            <span class="meta-date">{{ latest_video.date }}</span>
            {% endif %}
          </div>
          <h3 class="featured-video-title">{{ latest_video.title }}</h3>
          {% if latest_video.brief %}
          <p class="featured-video-brief">{{ latest_video.brief }}</p>
          {% endif %}
        </div>
      </div>
      <div class="featured-video-actions">
        <a href="{{ latest_video.url }}" class="btn btn-video" target="_blank" rel="noopener noreferrer">
          <span>前往观看</span>
          <span aria-hidden="true">↗</span>
        </a>
        <a href="{{ '/videos/' | relative_url }}" class="btn btn-secondary">
          <span>全部视频</span>
        </a>
      </div>
    </div>
    {% endif %}
  </div>
</section>

<!-- ===== 经历与教育背景 ===== -->
<section id="experience" class="section section-alt">
  <div class="container home-container">
    <div class="section-head">
      <div>
        <span class="section-kicker">02 / BACKGROUND</span>
        <h2 class="section-heading">工作经历与教育背景</h2>
      </div>
    </div>

    <div class="background-grid">
      <!-- 工作经历 -->
      <div class="background-col">
        <h3 class="col-label">Experience</h3>
        <div class="timeline-list">
          {% for job in site.data.experience.jobs %}
          <article class="surface-card timeline-card{% if job.current %} is-current{% endif %}">
            <div class="timeline-head">
              <div>
                <h4 class="timeline-org">{{ job.company }}</h4>
                <p class="timeline-role">{{ job.position }}</p>
              </div>
              <div class="timeline-meta">
                <span class="meta-date">{{ job.start_date }} — {{ job.end_date }}</span>
                {% if job.location %}
                <span class="timeline-loc">{{ job.location }}</span>
                {% endif %}
              </div>
            </div>

            {% if job.description %}
            {% assign desc_items = job.description | split: '<br>' %}
            <ul class="timeline-bullets">
              {% for line in desc_items %}
                {% assign clean_line = line | strip | remove_first: '•' | strip %}
                {% if clean_line != '' %}
                <li>{{ clean_line }}</li>
                {% endif %}
              {% endfor %}
            </ul>
            {% endif %}

            {% if job.highlights %}
            <ul class="timeline-bullets">
              {% for highlight in job.highlights %}
              <li>{{ highlight }}</li>
              {% endfor %}
            </ul>
            {% endif %}
          </article>
          {% endfor %}
        </div>
      </div>

      <!-- 教育背景 -->
      <div class="background-col">
        <h3 class="col-label">Education</h3>
        <div class="timeline-list">
          {% for edu in site.data.education.degrees %}
          <article class="surface-card timeline-card">
            <div class="timeline-head">
              <div>
                <h4 class="timeline-org">{{ edu.school }}</h4>
                <p class="timeline-role">{{ edu.degree_ch }}</p>
              </div>
              <div class="timeline-meta">
                <span class="meta-date">{{ edu.start_year }} — {{ edu.end_year }}</span>
              </div>
            </div>
            {% if edu.degree_en %}
            <p class="timeline-sub">{{ edu.degree_en }}</p>
            {% endif %}
            {% if edu.description %}
            <p class="timeline-desc">{{ edu.description }}</p>
            {% endif %}
          </article>
          {% endfor %}
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ===== 联系方式 ===== -->
<section id="contact" class="section">
  <div class="container home-container">
    <div class="contact-panel surface-card">
      <div class="contact-panel-text">
        <span class="section-kicker">03 / CONTACT</span>
        <h2 class="contact-panel-title">保持联系</h2>
        <p class="contact-panel-desc">
          对集合通信、AI 芯片互联架构或分布式系统优化感兴趣，或者发现笔记中有待探讨之处，欢迎随时邮件交流。
        </p>
      </div>
      <div class="contact-panel-actions">
        <a href="mailto:{{ site.author.email }}" class="btn btn-primary">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <rect width="20" height="16" x="2" y="4" rx="2"></rect>
            <path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"></path>
          </svg>
          <span>{{ site.author.email }}</span>
        </a>
        {% if site.author.github %}
        <a href="https://github.com/{{ site.author.github }}" class="btn btn-secondary" target="_blank" rel="noopener noreferrer">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4"></path>
            <path d="M9 18c-4.51 2-5-2-7-2"></path>
          </svg>
          <span>GitHub / {{ site.author.github }}</span>
        </a>
        {% endif %}
      </div>
    </div>
  </div>
</section>
