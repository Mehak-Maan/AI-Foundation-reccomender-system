# Design System & Theme Specification — AI Foundation Shade Recommender

## 1. Aesthetic Vision: Luxury Beauty & Glassmorphism
The user interface is designed to emulate modern high-end cosmetic diagnostic interfaces (similar to Sephora, MAC Cosmetics, and Fenty Beauty). It combines a dark backdrop with glassmorphic cards, smooth hover micro-interactions, vibrant color accents, and crisp typography.

---

## 2. Color Palette & Visual Tokens

### 2.1 Primary & Background Colors
- **App Background (`--bg-primary`):** `#0D0F12` (Deep Charcoal Black)
- **Secondary Background (`--bg-secondary`):** `#161920` (Dark Slate)
- **Glass Card Fill (`--glass-bg`):** `rgba(26, 30, 40, 0.65)` (Semi-transparent Slate)
- **Glass Card Border (`--glass-border`):** `rgba(255, 255, 255, 0.12)` (Subtle White Glow)

### 2.2 Accent & Interactive Colors
- **Primary Accent (`--accent-gold`):** `#E2B066` (Rose Gold / Warm Ochre)
- **Secondary Accent (`--accent-pink`):** `#E85D75` (Cosmetic Blush Pink)
- **Success Glow (`--accent-green`):** `#2EC4B6` (Jade Emerald)
- **Text Primary (`--text-primary`):** `#F8F9FA` (Pure Crisp White)
- **Text Secondary (`--text-secondary`):** `#A0AAB8` (Soft Slate Gray)

---

## 3. Typography Hierarchy
- **Font Family:** System UI Stack (`-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif`)
- **Title (H1):** `2.4rem` / Semi-Bold `700` / Rose Gold Gradient
- **Section Heading (H2/H3):** `1.5rem` / Medium `600` / `#F8F9FA`
- **Body Text:** `1.0rem` / Regular `400` / `#A0AAB8`
- **Badge / Code Text:** `0.85rem` / Monospace / `#E2B066`

---

## 4. UI Component Patterns

### 4.1 Glassmorphic Cards
```css
.glass-card {
    background: rgba(26, 30, 40, 0.65);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
}
```

### 4.2 Recommendation Cards
Top 3 recommendation cards feature:
- Highlighted rank badge (`#1 Best Match`, `#2 Secondary Match`, `#3 Alternative Match`).
- Brand logo & product title header.
- Dynamic color swatch circle with subtle shadow depth.
- Animated progress bar indicating confidence percentage.
- Expandable explainability rationale box.

---

## 5. Micro-Interactions & Motion
- **Card Hover:** Subtle elevation lift (`transform: translateY(-4px)`) with enhanced border opacity.
- **Swatch Preview:** Circular color swatches grow on hover (`transform: scale(1.08)`).
- **Progress Bars:** Smooth linear transition filling up confidence percentage bars.
