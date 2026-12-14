import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { Instrument_Sans, Instrument_Serif, IBM_Plex_Mono } from 'next/font/google';
import { RootProvider } from 'fumadocs-ui/provider';
import './globals.css';

const instrumentSans = Instrument_Sans({
  subsets: ['latin'],
  weight: ['400', '500', '600', '700'],
  variable: '--font-instrument-sans',
  display: 'swap',
});

const instrumentSerif = Instrument_Serif({
  subsets: ['latin'],
  weight: ['400'],
  style: ['normal', 'italic'],
  variable: '--font-instrument-serif',
  display: 'swap',
});

const ibmPlexMono = IBM_Plex_Mono({
  subsets: ['latin'],
  weight: ['400', '500'],
  variable: '--font-ibm-plex-mono',
  display: 'swap',
});

export const metadata: Metadata = {
  metadataBase: new URL('https://zako.kosal.dev'),
  title: {
    default: 'zako — Native CUDA Inference Engine for Qwen4-35B-A3B',
    template: '%s · zako',
  },
  description:
    'Native C++17 / CUDA inference engine for Qwen4-35B-A3B at 256K context across sm_86, sm_120a, and sm_121a. Zero-DIFF greedy parity, distribution-exact speculative decoding, and hard memory contracts.',
  openGraph: {
    title: 'zako — Native CUDA Inference Engine for Qwen4-35B-A3B',
    description:
      '4,248 tok/s GB10 prefill, 337 tok/s sm_120a hybrid decode, 40.5 tok/s in 4.60 GiB sm_86 VRAM, 256K context with 0-DIFF parity.',
    url: 'https://zako.kosal.dev',
    siteName: 'zako',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'zako — Native CUDA Inference Engine for Qwen4-35B-A3B',
    description:
      'Native C++17 / CUDA inference engine for Qwen4-35B-A3B at 256K context across sm_86, sm_120a, and sm_121a.',
  },
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${instrumentSans.variable} ${instrumentSerif.variable} ${ibmPlexMono.variable}`}
    >
      <body className="min-h-screen bg-paper text-ink antialiased">
        <RootProvider
          theme={{
            defaultTheme: 'system',
            storageKey: 'theme',
            enableSystem: true,
            attribute: 'class',
            disableTransitionOnChange: true,
          }}
        >
          {children}
        </RootProvider>
      </body>
    </html>
  );
}
