import scrapy
from scrapy.crawler import CrawlerProcess
from scrapy.linkextractors import LinkExtractor
import re

class WikipediaSpider(scrapy.Spider):
    name = "wikipedia"
    allowed_domains = ["en.wikipedia.org"]
    start_urls = ['https://en.wikipedia.org/wiki/Science']

    scraped_count = 0
    target_count = 1000

    custom_settings = {
        'LOG_LEVEL': 'INFO',
        'CLOSESPIDER_ITEMCOUNT': target_count,
        'ROBOTSTXT_OBEY': True,
        'AUTOTHROTTLE_ENABLED': True,
        'DOWNLOAD_DELAY': 0.5,
        'FEEDS': {
            # Changed filename again to reflect structure
            'wikipedia_articles_structured.jsonl': {
                'format': 'jsonlines',
                'encoding': 'utf8',
                'overwrite': True,
            },
        }
    }

    link_extractor = LinkExtractor(
        allow=r'wiki/(?!.*:).*$',
        deny=[
            r'wiki/Main_Page'
        ],
        restrict_css='#mw-content-text'
    )

    def parse(self, response):
        title = response.css('h1#firstHeading *::text').get()
        is_article = title and '/wiki/' in response.url and ':' not in response.url.split('/wiki/', 1)[1]

        if is_article:
            # use XPath to get text from desired block elements, excluding any
            # text nodes that are inside <style> (TemplateStyles) or <script> tags.
            xpath_expr = (
                "//div[@id='mw-content-text']//div[contains(@class,'mw-parser-output')]"
                "//*[self::p or self::h2 or self::h3 or self::h4 or self::h5 or self::h6 or self::li]"
                "/descendant::text()[not(ancestor::style) and not(ancestor::script)]"
            )
            main_texts = response.xpath(xpath_expr).getall()

            full_text_content = ' '.join(t.strip() for t in main_texts if t and t.strip())
            # Remove footnote jump markers like [12], [edit]
            full_text_content = re.sub(r'\[\d+\]|\[edit\]|\[\w+\s+edit\]', '', full_text_content)
            # Remove any stray CSS rule lines that slipped through (defensive)
            # Pattern: multiple selectors with braces
            full_text_content = re.sub(r'(?:\.[^{]+\{[^}]*\})+', ' ', full_text_content)
            # Collapse excessive whitespace
            full_text_content = re.sub(r'\s{2,}', ' ', full_text_content).strip()

            # Extract category link texts separately
            category_texts = response.css('#catlinks ul li a::text').getall()
            # Clean category names (remove extra spaces)
            categories = [cat.strip() for cat in category_texts if cat.strip()]

            # Only yield if text content was found
            if full_text_content:
                self.scraped_count += 1
                self.log(f'Scraped article #{self.scraped_count}: {title.strip()}')
                yield {
                    'url': response.url,
                    'title': title.strip(),
                    'text': full_text_content,
                    'categories': categories
                }

        # Follow links if target not reached
        if self.scraped_count < self.target_count:
            links = self.link_extractor.extract_links(response)
            for link in links:
                yield scrapy.Request(link.url, callback=self.parse)


if __name__ == "__main__":
    process = CrawlerProcess()
    process.crawl(WikipediaSpider)
    process.start()
