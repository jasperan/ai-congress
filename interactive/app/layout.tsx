import type { Metadata } from "next";
import { Cinzel, Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

const cinzel = Cinzel({
  variable: "--font-cinzel",
  weight: ["500"],
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "AI Congress — how the council decides",
  description:
    "An interactive reader on how a council of local LLMs debates a question, clusters answers by meaning and returns a weighted verdict. Ten chapters, one working mechanism each.",
  openGraph: {
    title: "AI Congress — how the council decides",
    description:
      "Ten interactive chapters on swarm modes, semantic voting, debate, reasoning, agent handoff, retrieval and resilience.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${geistSans.variable} ${geistMono.variable} ${cinzel.variable} h-full antialiased`}
    >
      <body suppressHydrationWarning className="min-h-full flex flex-col bg-background text-foreground">
        {children}
      </body>
    </html>
  );
}
