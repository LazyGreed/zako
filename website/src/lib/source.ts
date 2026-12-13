import { docs } from '@/.source';
import { loader } from 'fumadocs-core/source';

const mdxSource = docs.toFumadocsSource();
const files =
  typeof mdxSource.files === 'function'
    ? (mdxSource.files as () => typeof mdxSource.files)()
    : mdxSource.files;

export const source = loader({
  baseUrl: '/docs',
  source: {
    ...mdxSource,
    files,
  },
});
