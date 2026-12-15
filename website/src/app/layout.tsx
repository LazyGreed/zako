import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { Instrument_Sans, Instrument_Serif, IBM_Plex_Mono } from 'next/font/google';
import { RootProvider } from 'fumadocs-ui/provider';
import './globals.css';
import project from '../../content/project.json';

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
  metadataBase: new URL(project.website),
  title: { default: 'zako — Native CUDA inference', template: '%s · zako' },
  description: project.description,
  openGraph: {
    title: 'zako — Native CUDA inference',
    description: project.description,
    url: project.website,
    siteName: project.name,
    type: 'website',
  },
  twitter: {
    card: 'summary',
    title: 'zako — Native CUDA inference',
    description: project.description,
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
