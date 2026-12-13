import {
  File, List, MessageSquare, Network, ScanText, Settings, SlidersHorizontal, Sparkles,
  type LucideProps,
} from "lucide-react";
import type { ComponentType } from "react";

const MAP: Record<string, ComponentType<LucideProps>> = {
  settings: Settings,
  sparkles: Sparkles,
  scan: ScanText,
  message: MessageSquare,
  list: List,
  file: File,
  sliders: SlidersHorizontal,
  network: Network,
};

export function CategoryIcon({ name, ...rest }: { name: string } & LucideProps) {
  const Icon = MAP[name] ?? Settings;
  return <Icon strokeWidth={1.75} {...rest} />;
}
