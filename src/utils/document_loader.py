"""
Document loading and text processing utilities.

This module handles loading documents from various sources and converting them
into chunks suitable for embedding and retrieval.
"""

import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterator
import uuid
import re

from src.models.schemas import DocumentChunk
from src.core.config import settings


class TextSplitter:
    """
    Intelligent text splitter that creates overlapping chunks.
    
    This is crucial for RAG because:
    1. Large documents need to be split for embedding models
    2. Overlapping ensures context isn't lost at boundaries
    3. Proper chunking improves retrieval quality
    """
    
    def __init__(
        self, 
        chunk_size: int = None, 
        chunk_overlap: int = None,
        separators: List[str] = None
    ):
        """
        Initialize the text splitter.
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use for splitting (in order of preference)
        """
        self.chunk_size = chunk_size or settings.rag.chunk_size
        self.chunk_overlap = chunk_overlap or settings.rag.chunk_overlap
        
        # Separators in order of preference (most natural to least)
        self.separators = separators or [
            "\n\n",  # Paragraph breaks (best)
            "\n",    # Line breaks (good)
            ". ",    # Sentence endings (okay)
            "! ",    # Exclamation endings
            "? ",    # Question endings
            "; ",    # Semicolons
            ", ",    # Commas
            " ",     # Word boundaries (last resort)
            ""       # Character level (very last resort)
        ]
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks using hierarchical separators.
        
        Args:
            text: Input text to split
            
        Returns:
            List of text chunks with appropriate overlap
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        current_chunk = ""
        
        # Try each separator in order of preference
        for separator in self.separators:
            if separator in text:
                return self._split_by_separator(text, separator)
        
        # Fallback to character-level splitting
        return self._split_by_characters(text)
    
    def _split_by_separator(self, text: str, separator: str) -> List[str]:
        """Split text using a specific separator."""
        sections = text.split(separator)
        chunks = []
        current_chunk = ""
        
        for section in sections:
            # If adding this section would exceed chunk size
            if len(current_chunk) + len(section) + len(separator) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    
                    # Start new chunk with overlap from previous chunk
                    overlap_text = self._get_overlap_text(current_chunk)
                    current_chunk = overlap_text + separator + section
                else:
                    # Section itself is too large, split it further
                    if len(section) > self.chunk_size:
                        sub_chunks = self._split_large_section(section)
                        chunks.extend(sub_chunks[:-1])
                        current_chunk = sub_chunks[-1]
                    else:
                        current_chunk = section
            else:
                if current_chunk:
                    current_chunk += separator + section
                else:
                    current_chunk = section
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
            
        return chunks
    
    def _split_by_characters(self, text: str) -> List[str]:
        """Fallback character-level splitting."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk = text[start:end]
            chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start <= 0:
                start = end
                
        return chunks
    
    def _get_overlap_text(self, text: str) -> str:
        """Get overlap text from the end of current chunk."""
        if len(text) <= self.chunk_overlap:
            return text
        return text[-self.chunk_overlap:]
    
    def _split_large_section(self, section: str) -> List[str]:
        """Recursively split sections that are too large."""
        if len(section) <= self.chunk_size:
            return [section]
        
        # Try next level of separators
        for separator in self.separators[1:]:
            if separator in section:
                return self._split_by_separator(section, separator)
        
        # Character-level split as last resort
        return self._split_by_characters(section)


class DocumentLoader:
    """
    Loads and processes documents from various sources.
    
    Supports:
    - Text files (.txt)
    - Markdown files (.md)
    - Future: PDF, Word documents, etc.
    """
    
    def __init__(self):
        """Initialize document loader."""
        self.text_splitter = TextSplitter()
        self.supported_extensions = {'.txt', '.md', '.markdown'}
    
    def load_documents_from_directory(self, directory_path: str) -> List[DocumentChunk]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to directory containing documents
            
        Returns:
            List of document chunks ready for embedding
        """
        directory = Path(directory_path)
        if not directory.exists():
            raise FileNotFoundError(f"Directory {directory_path} not found")
        
        chunks = []
        for file_path in directory.glob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                file_chunks = self.load_document(str(file_path))
                chunks.extend(file_chunks)
                print(f"✅ Loaded {len(file_chunks)} chunks from {file_path.name}")
        
        print(f"📚 Total loaded: {len(chunks)} chunks from {len(list(directory.glob('*')))} files")
        return chunks
    
    def load_document(self, file_path: str) -> List[DocumentChunk]:
        """
        Load a single document and split it into chunks.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of document chunks
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File {file_path} not found")
        
        # Read file content
        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(path, 'r', encoding='latin-1') as f:
                content = f.read()
        
        # Clean content
        content = self._clean_text(content)
        
        # Split into chunks
        text_chunks = self.text_splitter.split_text(content)
        
        # Create document chunks with metadata
        document_id = self._generate_document_id(path)
        chunks = []
        
        for i, chunk_content in enumerate(text_chunks):
            chunk_id = f"{document_id}_chunk_{i:03d}"
            
            chunk = DocumentChunk(
                id=chunk_id,
                document_id=document_id,
                content=chunk_content,
                metadata={
                    "source_file": str(path),
                    "filename": path.name,
                    "chunk_index": i,
                    "total_chunks": len(text_chunks),
                    "file_size": path.stat().st_size,
                    "chunk_size": len(chunk_content),
                }
            )
            chunks.append(chunk)
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text content.
        
        Args:
            text: Raw text content
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove empty lines and excessive line breaks
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
        
        # Remove special characters that might interfere with processing
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}\"\'\/\\\n]', ' ', text)
        
        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        
        return text.strip()
    
    def _generate_document_id(self, file_path: Path) -> str:
        """
        Generate a unique document ID based on file path and content hash.
        
        Args:
            file_path: Path to the document
            
        Returns:
            Unique document identifier
        """
        # Create hash based on file path and modification time
        path_str = str(file_path.absolute())
        mod_time = str(file_path.stat().st_mtime)
        
        hash_input = f"{path_str}_{mod_time}"
        doc_hash = hashlib.md5(hash_input.encode()).hexdigest()[:8]
        
        # Create readable document ID
        filename_base = file_path.stem
        return f"doc_{filename_base}_{doc_hash}"


# Utility functions for document processing
def create_sample_documents(output_dir: str = "data/documents") -> None:
    """
    Create sample product documents for testing and demonstration.
    
    Args:
        output_dir: Directory to create sample documents
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    sample_documents = {
        "wireless_headphones.txt": """
Wireless Noise-Cancelling Headphones - Premium Audio Experience

Our premium wireless headphones deliver exceptional sound quality with advanced noise-cancelling technology. 
Perfect for music lovers, professionals, and travelers who demand the best audio experience.

Key Features:
- Active Noise Cancellation (ANC) technology reduces ambient noise by up to 95%
- High-resolution 40mm drivers deliver crisp, clear audio across all frequencies
- 30-hour battery life with quick charge (10 minutes = 3 hours playback)
- Bluetooth 5.0 connectivity with multipoint pairing
- Comfortable over-ear design with premium memory foam padding
- Built-in microphone with crystal-clear voice calls
- Touch controls for music, calls, and voice assistant activation

Technical Specifications:
- Frequency Response: 20Hz - 40kHz
- Impedance: 32 ohms
- Driver Size: 40mm dynamic drivers
- Battery: 1000mAh lithium-ion
- Charging: USB-C fast charging
- Weight: 280g
- Colors: Black, Silver, Blue

The headphones come with a premium carrying case, USB-C charging cable, and 3.5mm audio cable 
for wired connection. Perfect for long flights, commuting, or focused work sessions.

Price: $299.99
Warranty: 2 years international warranty
""",
        
        "smartphone_pro.txt": """
Smartphone Pro - Next Generation Mobile Technology

The Smartphone Pro represents the pinnacle of mobile innovation, combining cutting-edge technology 
with elegant design. Built for users who demand performance, photography excellence, and reliability.

Display & Design:
- 6.7-inch OLED display with 120Hz refresh rate
- 3200 x 1440 resolution (515 PPI)
- Gorilla Glass Victus protection
- IP68 water and dust resistance
- Premium aluminum and glass construction
- Available in Midnight Black, Ocean Blue, and Rose Gold

Camera System:
- Triple camera system with computational photography
- 108MP main sensor with optical image stabilization
- 12MP ultra-wide lens (120° field of view)
- 10MP telephoto lens with 3x optical zoom
- 32MP front-facing camera with AI beautification
- 8K video recording at 30fps
- Night mode, Portrait mode, Pro mode available

Performance:
- Latest generation octa-core processor
- 12GB RAM with 256GB/512GB storage options
- 5G connectivity with global band support
- Wi-Fi 6E, Bluetooth 5.2, NFC
- Dual SIM support (nano-SIM + eSIM)

Battery & Charging:
- 5000mAh battery with all-day performance
- 65W fast charging (0-100% in 35 minutes)
- 15W wireless charging
- 5W reverse wireless charging

Security & Software:
- In-display fingerprint scanner
- 3D face recognition
- Latest Android with 5 years of security updates
- Enhanced privacy controls and data protection

Price: $1,199.99 (256GB) / $1,399.99 (512GB)
Colors: Midnight Black, Ocean Blue, Rose Gold
Warranty: 1 year limited warranty with premium support
""",
        
        "smart_watch.txt": """
Smart Watch Series X - Your Ultimate Health and Fitness Companion

The Smart Watch Series X combines advanced health monitoring, fitness tracking, and smart connectivity 
in a sleek, comfortable design. Perfect for athletes, health enthusiasts, and busy professionals.

Health Monitoring:
- Advanced heart rate monitoring with ECG capability
- Blood oxygen level (SpO2) monitoring
- Sleep tracking with detailed sleep stage analysis
- Stress level monitoring with guided breathing exercises
- Menstrual cycle tracking
- Fall detection with emergency SOS
- Hand washing timer and reminders

Fitness Features:
- GPS + GLONASS + Galileo for precise workout tracking
- 100+ workout modes including running, cycling, swimming, yoga
- Water resistant up to 100 meters (swim-proof)
- Built-in compass and altimeter
- Automatic workout detection
- Recovery time recommendations
- VO2 max measurement

Smart Features:
- Large 1.78-inch Always-On Retina display
- Digital Crown with haptic feedback
- Siri voice assistant built-in
- Cellular connectivity option (GPS + Cellular model)
- App Store with thousands of compatible apps
- Apple Pay contactless payments
- Music storage (32GB) and streaming

Battery & Performance:
- All-day 18-hour battery life
- Fast charging (0-80% in 45 minutes)
- Low power mode extends battery to 36 hours
- Latest S8 processor for smooth performance

Customization:
- Interchangeable bands in various materials and colors
- Sport Band, Leather Loop, Milanese Loop, and more
- Thousands of watch faces including customizable complications
- Always-On display with theater mode

Compatibility:
- Requires iPhone 8 or later with iOS 16 or later
- Seamless integration with Apple ecosystem
- Health data syncs with Apple Health app

Price: $399.99 (GPS) / $499.99 (GPS + Cellular)
Band Options: Sport Band, Solo Loop, Braided Solo Loop, Leather Link
Warranty: 1 year limited warranty with AppleCare+ available
""",

        "laptop_gaming.txt": """
Gaming Laptop Pro - Ultimate Performance for Gaming and Content Creation

The Gaming Laptop Pro delivers desktop-class performance in a portable form factor. Engineered for 
serious gamers, streamers, and content creators who demand the best.

Display:
- 17.3-inch QHD display (2560 x 1440)
- 165Hz refresh rate with G-Sync technology
- 100% sRGB color accuracy
- Anti-glare coating with slim bezels
- Advanced cooling system prevents thermal throttling

Performance:
- Latest Intel Core i9 processor (12 cores, 20 threads)
- NVIDIA GeForce RTX 4080 graphics card
- 32GB DDR5 RAM (expandable to 64GB)
- 1TB NVMe SSD + 2TB HDD storage
- Advanced vapor chamber cooling
- Customizable RGB mechanical keyboard

Gaming Features:
- Ray tracing and DLSS support
- VR Ready with multiple display outputs
- Advanced audio with 7.1 surround sound
- Dedicated gaming mode with performance optimization
- Overclocking capabilities with MSI Dragon Center
- Multiple USB ports including Thunderbolt 4

Connectivity:
- Wi-Fi 6E and Bluetooth 5.3
- Ethernet port for stable gaming connections
- HDMI 2.1 and DisplayPort outputs
- Multiple USB-A and USB-C ports
- Audio jack and microphone input
- SD card reader for content creators

Build Quality:
- Premium aluminum construction
- RGB lighting zones (keyboard, logo, accents)
- Reinforced hinges for durability
- Advanced thermal management system
- Tool-less upgrade access panels

Battery & Power:
- 90Wh battery for extended gaming sessions
- 280W high-performance adapter
- USB-C charging support for lighter tasks
- Power management profiles for different scenarios

Price: $2,799.99
Weight: 6.2 lbs
Dimensions: 15.6 x 11.2 x 1.1 inches
Warranty: 2 year international warranty with premium support
""",

        "bluetooth_speaker.txt": """
Premium Bluetooth Speaker - 360-Degree Sound Experience

Our premium Bluetooth speaker delivers exceptional audio quality with immersive 360-degree sound. 
Perfect for home, office, outdoor adventures, and social gatherings.

Audio Performance:
- 360-degree omnidirectional sound design
- Dual precision drivers with passive radiators
- Deep bass response down to 50Hz
- Crystal clear highs up to 20kHz
- Adaptive EQ adjusts to environment automatically
- Maximum output: 25 watts RMS

Connectivity:
- Bluetooth 5.0 with aptX HD codec support
- 100-foot wireless range in open space
- Multi-device pairing (connect up to 8 devices)
- NFC one-touch pairing
- 3.5mm aux input for wired connections
- USB-C charging port

Smart Features:
- Built-in voice assistant (Alexa, Google Assistant)
- Smart home integration capabilities
- True Wireless Stereo (TWS) for stereo pairing
- Touch-sensitive control panel
- LED light ring with customizable colors
- Mobile app for advanced controls

Durability:
- IPX7 waterproof rating
- Shock-resistant rubberized exterior
- UV-resistant materials for outdoor use
- Drop-tested from 6 feet
- Sand and dust resistant design

Battery:
- 20-hour continuous playback time
- Fast charging (3 hours full charge)
- USB-C charging with power bank function
- Battery level indicator
- Auto power-off feature saves battery

Price: $199.99
Colors: Midnight Black, Arctic White, Ocean Blue, Forest Green
Dimensions: 8.5 x 8.5 x 4.2 inches
Weight: 2.8 lbs
Warranty: 18 months warranty with dedicated support
"""
    }
    
    for filename, content in sample_documents.items():
        file_path = output_path / filename
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content.strip())
    
    print(f"Created {len(sample_documents)} sample documents in {output_dir}")
    print("Sample documents:")
    for filename in sample_documents.keys():
        print(f"  - {filename}")


if __name__ == "__main__":
    # Example usage
    loader = DocumentLoader()
    
    # Create sample documents if they don't exist
    create_sample_documents()
    
    # Load documents from the sample directory
    try:
        chunks = loader.load_documents_from_directory("data/documents")
        print(f"Successfully loaded {len(chunks)} chunks")
        
        # Display sample chunk information
        if chunks:
            sample_chunk = chunks[0]
            print(f"\nSample chunk:")
            print(f"ID: {sample_chunk.id}")
            print(f"Document ID: {sample_chunk.document_id}")
            print(f"Content preview: {sample_chunk.content[:100]}...")
            print(f"Metadata: {sample_chunk.metadata}")
            
    except Exception as e:
        print(f"Error loading documents: {e}")
        print("Make sure the data/documents directory exists and contains text files.")