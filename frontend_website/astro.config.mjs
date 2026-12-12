// @ts-check
import { defineConfig } from 'astro/config';

import tailwindcss from '@tailwindcss/vite';

// https://astro.build/config
export default defineConfig({
  vite: {
    plugins: [tailwindcss()],
  },
  site: 'https://scary-spirit-r5qrx9w455x2p7pj-4321.app.github.dev/',
  // base: 'my-repo',
});
