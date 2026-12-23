import { useCallback, useEffect, useState } from 'react';
import { getDocuments, getDocumentText } from '../api/documents';

const MAX_SOURCE_CHARACTERS = 14000;

export function useBookLibrary() {
  const [documents, setDocuments] = useState([]);
  const [selectedFilename, setSelectedFilename] = useState('');
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState('');

  const refresh = useCallback(async () => {
    setIsLoading(true);
    setError('');
    try {
      const books = await getDocuments();
      setDocuments(books);
      setSelectedFilename((current) => (
        books.some((book) => book.filename === current)
          ? current
          : books[0]?.filename || ''
      ));
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function readSelectedBook() {
    if (!selectedFilename) {
      throw new Error('Upload a PDF in My Books before using this tool.');
    }
    const document = await getDocumentText(selectedFilename);
    const truncated = document.text.length > MAX_SOURCE_CHARACTERS;
    return {
      ...document,
      text: document.text.slice(0, MAX_SOURCE_CHARACTERS),
      truncated,
    };
  }

  return {
    documents,
    selectedFilename,
    setSelectedFilename,
    isLoading,
    error,
    refresh,
    readSelectedBook,
  };
}
