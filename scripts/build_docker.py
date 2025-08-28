#!/usr/bin/env python3
"""
Docker build and deployment script for the RAG pipeline.
"""

import subprocess
import sys
import os
import time
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{description}...")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"Success: {description}")
        if result.stdout.strip():
            print(f"Output: {result.stdout.strip()}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {description} failed")
        print(f"Exit code: {e.returncode}")
        if e.stdout:
            print(f"Stdout: {e.stdout}")
        if e.stderr:
            print(f"Stderr: {e.stderr}")
        return False


def check_docker():
    """Check if Docker is installed and running."""
    print("Checking Docker installation...")
    
    if not run_command(["docker", "--version"], "Docker version check"):
        print("Docker is not installed. Please install Docker first.")
        return False
    
    if not run_command(["docker", "info"], "Docker daemon check"):
        print("Docker daemon is not running. Please start Docker.")
        return False
    
    return True


def check_env_file():
    """Check if .env file exists with required variables."""
    env_path = Path(".env")
    
    if not env_path.exists():
        print("Warning: .env file not found")
        print("Creating .env file from template...")
        
        template_path = Path(".env.example")
        if template_path.exists():
            with open(template_path) as f:
                template = f.read()
            
            with open(env_path, "w") as f:
                f.write(template)
            
            print("Created .env file. Please add your OpenAI API key.")
            return False
        else:
            print("Error: .env.example not found")
            return False
    
    # Check for required variables
    with open(env_path) as f:
        content = f.read()
    
    if "your-openai-api-key-here" in content:
        print("Warning: Please update OPENAI_API_KEY in .env file")
        return False
    
    return True


def build_docker_image():
    """Build the Docker image."""
    print("Building Docker image...")
    
    # Build production image
    if not run_command([
        "docker", "build", 
        "--target", "production",
        "-t", "product-query-bot-rag:latest",
        "-t", "product-query-bot-rag:production",
        "."
    ], "Docker image build"):
        return False
    
    # Build development image
    if not run_command([
        "docker", "build",
        "--target", "development", 
        "-t", "product-query-bot-rag:dev",
        "."
    ], "Development Docker image build"):
        return False
    
    return True


def test_docker_image():
    """Test the Docker image."""
    print("Testing Docker image...")
    
    # Test that the image can start
    container_name = "rag-test-container"
    
    # Stop any existing test container
    subprocess.run(["docker", "stop", container_name], 
                  capture_output=True, stderr=subprocess.DEVNULL)
    subprocess.run(["docker", "rm", container_name], 
                  capture_output=True, stderr=subprocess.DEVNULL)
    
    # Start test container
    if not run_command([
        "docker", "run", "-d",
        "--name", container_name,
        "--env-file", ".env",
        "-p", "8002:8000",
        "product-query-bot-rag:latest"
    ], "Start test container"):
        return False
    
    # Wait for container to start
    print("Waiting for container to initialize...")
    time.sleep(10)
    
    # Check container health
    if not run_command([
        "docker", "exec", container_name,
        "curl", "-f", "http://localhost:8000/health"
    ], "Container health check"):
        print("Health check failed, checking logs...")
        subprocess.run(["docker", "logs", container_name])
        
        # Cleanup
        subprocess.run(["docker", "stop", container_name], capture_output=True)
        subprocess.run(["docker", "rm", container_name], capture_output=True)
        return False
    
    print("Docker image test successful!")
    
    # Cleanup test container
    subprocess.run(["docker", "stop", container_name], capture_output=True)
    subprocess.run(["docker", "rm", container_name], capture_output=True)
    
    return True


def deploy_with_compose():
    """Deploy using docker-compose."""
    print("Deploying with docker-compose...")
    
    # Stop any existing deployment
    subprocess.run(["docker-compose", "down"], capture_output=True)
    
    # Start services
    if not run_command([
        "docker-compose", "up", "-d", "--build"
    ], "Docker Compose deployment"):
        return False
    
    # Wait for services to start
    print("Waiting for services to start...")
    time.sleep(15)
    
    # Check service status
    if not run_command([
        "docker-compose", "ps"
    ], "Service status check"):
        return False
    
    return True


def main():
    """Main build and deploy process."""
    print("Docker Build and Deployment Script")
    print("=" * 50)
    
    # Change to project root
    os.chdir(Path(__file__).parent.parent)
    
    # Pre-flight checks
    if not check_docker():
        return False
    
    if not check_env_file():
        print("Please configure .env file and run again.")
        return False
    
    # Build process
    if not build_docker_image():
        print("Docker build failed")
        return False
    
    # Test the built image
    if not test_docker_image():
        print("Docker image test failed")
        return False
    
    # Deploy with compose
    deploy_option = input("\nDeploy with docker-compose? (y/n): ").lower().strip()
    if deploy_option == 'y':
        if not deploy_with_compose():
            print("Docker Compose deployment failed")
            return False
        
        print("\nDeployment successful!")
        print("API available at: http://localhost:8000")
        print("Documentation: http://localhost:8000/docs")
        print("Health check: http://localhost:8000/health")
        print("\nTo stop: docker-compose down")
    
    print("\nDocker build completed successfully!")
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)