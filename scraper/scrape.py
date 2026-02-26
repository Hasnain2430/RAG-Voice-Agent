"""Web scraper for Sunmarke School website."""

import cloudscraper
from bs4 import BeautifulSoup
import json
import time
import re
from typing import Optional
from pathlib import Path

# URLs to scrape from Sunmarke School website
URLS_TO_SCRAPE = [
    # Homepage
    ("https://www.sunmarke.com/", "Homepage", "general"),

    # Welcome / About
    ("https://www.sunmarke.com/welcome/our-purpose/", "Our Purpose", "about"),
    ("https://www.sunmarke.com/about/mission-vision-values/", "Mission Vision Values", "about"),
    ("https://www.sunmarke.com/about/our-campus/", "Our Campus & Facilities", "facilities"),
    ("https://www.sunmarke.com/about/sunmarke-alumni/", "Alumni", "about"),
    ("https://www.sunmarke.com/about/the-achievement-centre-inclusion-department/", "Inclusion Department", "about"),

    # Admissions
    ("https://www.sunmarke.com/admissions/tuition-fees/", "Tuition Fees", "fees"),
    ("https://www.sunmarke.com/admissions/faqs/", "Admissions FAQs", "admissions"),
    ("https://www.sunmarke.com/admissions/virtual-tour/", "Virtual Tour", "admissions"),

    # Learning - Early Years
    ("https://www.sunmarke.com/learning/nursery/our-approach/", "Nursery Approach", "curriculum"),
    ("https://www.sunmarke.com/learning/eyfs/our-approach-eyfs/", "EYFS Approach", "curriculum"),
    ("https://www.sunmarke.com/learning/eyfs/early-years-curriculum/", "Early Years Curriculum", "curriculum"),

    # Learning - Primary
    ("https://www.sunmarke.com/learning/primary/sports-pe-primary/", "Primary Sports & PE", "curriculum"),
    ("https://www.sunmarke.com/learning/primary/our-approach-primary/", "Primary Approach", "curriculum"),
    ("https://www.sunmarke.com/learning/primary/our-curriculum-primary/", "Primary Curriculum", "curriculum"),

    # Learning - Secondary
    ("https://www.sunmarke.com/learning/secondary/our-approach-secondary/", "Secondary Approach", "curriculum"),
    ("https://www.sunmarke.com/learning/secondary/our-curriculum-secondary/", "Secondary Curriculum", "curriculum"),
    ("https://www.sunmarke.com/learning/secondary/enriched-learning-secodary/", "Secondary Enriched Learning", "curriculum"),

    # Learning - Sixth Form
    ("https://www.sunmarke.com/learning/sixth-form/our-approach-sixth-form/", "Sixth Form Approach", "curriculum"),
    ("https://www.sunmarke.com/learning/sixth-form/a-levels/", "A-Levels", "curriculum"),
    ("https://www.sunmarke.com/learning/sixth-form/btecs/", "BTECs", "curriculum"),
    ("https://www.sunmarke.com/learning/sixth-form/ib-diploma-programme-ibdp/", "IB Diploma Programme", "curriculum"),
    ("https://www.sunmarke.com/learning/sixth-form/student-enrichment/", "Student Enrichment", "curriculum"),

    # Signature Programmes
    ("https://www.sunmarke.com/signature-programmes/global-language-academy/", "Global Language Academy", "programmes"),
    ("https://www.sunmarke.com/signature-programmes/university-career-readiness-programme/", "University & Career Readiness", "programmes"),
    ("https://www.sunmarke.com/signature-programmes/environment-and-sustainability/", "Environment & Sustainability", "programmes"),
    ("https://www.sunmarke.com/signature-programmes/fortes-pro-sports-academy/", "Fortes Pro Sports Academy", "programmes"),

    # Activities
    ("https://www.sunmarke.com/activities/sunmarke-free-ecas/", "Free Extracurricular Activities", "activities"),

    # Other
    ("https://www.sunmarke.com/faqs/", "General FAQs", "faqs"),
    ("https://www.sunmarke.com/Contact-Us/", "Contact Us", "contact"),
]

# Create a cloudscraper session to bypass Cloudflare
scraper = None


def get_scraper():
    """Get or create a cloudscraper session."""
    global scraper
    if scraper is None:
        scraper = cloudscraper.create_scraper(
            browser={
                'browser': 'chrome',
                'platform': 'windows',
                'desktop': True
            }
        )
    return scraper


def clean_text(text: str) -> str:
    """Clean extracted text by removing extra whitespace and special characters."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special unicode characters but keep basic punctuation
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    # Strip leading/trailing whitespace
    text = text.strip()
    return text


def extract_text_from_html(soup: BeautifulSoup) -> str:
    """Extract meaningful text content from parsed HTML."""
    # Remove script, style, nav, footer, and header tags
    for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'noscript', 'iframe', 'svg', 'path']):
        tag.decompose()

    # Try to find main content areas
    main_content = None

    # Common content containers
    content_selectors = [
        'main',
        'article',
        '.content',
        '.main-content',
        '.page-content',
        '#content',
        '.entry-content',
        '.post-content',
        '.elementor-widget-container',
        '.elementor-section',
    ]

    for selector in content_selectors:
        main_content = soup.select_one(selector)
        if main_content:
            break

    # If no main content found, use body
    if not main_content:
        main_content = soup.find('body')

    if not main_content:
        return ""

    # Extract text from paragraphs, headings, and list items
    text_parts = []

    for element in main_content.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'li', 'span', 'div', 'td', 'th']):
        text = element.get_text(separator=' ', strip=True)
        if text and len(text) > 15:  # Filter out very short text
            cleaned = clean_text(text)
            if len(cleaned) > 20:
                text_parts.append(cleaned)

    # Deduplicate while preserving order
    seen = set()
    unique_parts = []
    for part in text_parts:
        # Use a normalized version for comparison
        normalized = part.lower().strip()
        if normalized not in seen and len(part) > 25:
            seen.add(normalized)
            unique_parts.append(part)

    return '\n\n'.join(unique_parts)


def scrape_page(url: str, title: str, section: str) -> Optional[dict]:
    """Scrape a single page and return structured data."""
    print(f"Scraping: {title} ({url})")

    try:
        session = get_scraper()
        response = session.get(url, timeout=30)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'lxml')

        # Extract page title from HTML
        page_title = soup.find('title')
        page_title = page_title.get_text(strip=True) if page_title else title

        # Extract meta description
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        meta_desc = meta_desc.get('content', '') if meta_desc else ''

        # Extract main text content
        text_content = extract_text_from_html(soup)

        if not text_content or len(text_content) < 100:
            print(f"  Warning: Minimal content extracted from {url}")
            # Try to get any text from body as fallback
            body = soup.find('body')
            if body:
                text_content = clean_text(body.get_text(separator=' ', strip=True))

            if not text_content or len(text_content) < 100:
                return None

        return {
            'url': url,
            'title': title,
            'page_title': page_title,
            'section': section,
            'meta_description': clean_text(meta_desc) if meta_desc else '',
            'content': text_content,
            'content_length': len(text_content),
        }

    except Exception as e:
        print(f"  Error scraping {url}: {e}")
        return None


def scrape_all_pages() -> list[dict]:
    """Scrape all configured pages."""
    all_data = []

    for url, title, section in URLS_TO_SCRAPE:
        data = scrape_page(url, title, section)
        if data:
            all_data.append(data)
            print(f"  Success: {len(data['content'])} characters extracted")

        # Be polite - wait between requests
        time.sleep(2)

    return all_data


def save_scraped_data(data: list[dict], output_path: str = "data/scraped_content.json"):
    """Save scraped data to JSON file."""
    # Create data directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(data)} pages to {output_path}")


def main():
    """Main entry point for the scraper."""
    print("=" * 60)
    print("Sunmarke School Website Scraper")
    print("=" * 60)
    print(f"\nScraping {len(URLS_TO_SCRAPE)} pages...\n")

    # Scrape all pages
    scraped_data = scrape_all_pages()

    # Save to JSON
    save_scraped_data(scraped_data)

    # Print summary
    print("\n" + "=" * 60)
    print("Scraping Complete!")
    print("=" * 60)
    print(f"Pages scraped: {len(scraped_data)}/{len(URLS_TO_SCRAPE)}")

    if scraped_data:
        total_chars = sum(d['content_length'] for d in scraped_data)
        print(f"Total content: {total_chars:,} characters")

        # Print by section
        sections = {}
        for d in scraped_data:
            sections[d['section']] = sections.get(d['section'], 0) + 1
        print("\nPages by section:")
        for section, count in sorted(sections.items()):
            print(f"  {section}: {count}")


if __name__ == "__main__":
    main()
